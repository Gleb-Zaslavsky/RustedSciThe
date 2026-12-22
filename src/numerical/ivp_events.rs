//! Shared scalar-event definitions and prepared evaluators for IVP solvers.
//!
//! The numerical integrators own event crossing and interpolation policy.
//! This module only validates/prepares scalar expressions and provides an
//! allocation-free evaluation path for an already prepared event set.

use crate::symbolic::symbolic_engine::Expr;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;

/// Event crossing orientation along the direction in which the solver moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvpEventDirection {
    Rising,
    Falling,
    Either,
}

/// Effective evaluator used for event expressions, independent of the RHS
/// solver's own symbolic/AOT backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvpEventEvaluatorBackend {
    ExprLambdify,
}

/// One scalar event surface `g(t, y, parameters) = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct IvpEventDefinition {
    pub id: String,
    pub expression: Expr,
    pub direction: IvpEventDirection,
    pub terminal: bool,
}

impl IvpEventDefinition {
    pub fn new(
        id: impl Into<String>,
        expression: Expr,
        direction: IvpEventDirection,
        terminal: bool,
    ) -> Self {
        Self {
            id: id.into(),
            expression,
            direction,
            terminal,
        }
    }
}

/// Numerical limits for event root localization and occurrence recording.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IvpEventOptions {
    time_tolerance: f64,
    max_localization_iterations: usize,
    max_occurrences: usize,
}

impl IvpEventOptions {
    pub fn try_new(
        time_tolerance: f64,
        max_localization_iterations: usize,
        max_occurrences: usize,
    ) -> Result<Self, IvpEventConfigError> {
        if !time_tolerance.is_finite() || time_tolerance <= 0.0 {
            return Err(IvpEventConfigError::InvalidTimeTolerance(time_tolerance));
        }
        if max_localization_iterations == 0 {
            return Err(IvpEventConfigError::ZeroLocalizationIterations);
        }
        if max_occurrences == 0 {
            return Err(IvpEventConfigError::ZeroOccurrenceLimit);
        }
        Ok(Self {
            time_tolerance,
            max_localization_iterations,
            max_occurrences,
        })
    }

    pub fn time_tolerance(&self) -> f64 {
        self.time_tolerance
    }

    pub fn max_localization_iterations(&self) -> usize {
        self.max_localization_iterations
    }

    pub fn max_occurrences(&self) -> usize {
        self.max_occurrences
    }
}

/// Validation failures raised before an integrator starts numerical work.
#[derive(Debug, Clone, PartialEq)]
pub enum IvpEventConfigError {
    InvalidTimeTolerance(f64),
    ZeroLocalizationIterations,
    ZeroOccurrenceLimit,
    EmptyEventId,
    DuplicateEventId(String),
    DuplicateVariableName(String),
    UnknownSymbol { event_id: String, symbol: String },
}

impl fmt::Display for IvpEventConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTimeTolerance(value) => {
                write!(
                    f,
                    "event time tolerance must be positive and finite, got {value}"
                )
            }
            Self::ZeroLocalizationIterations => {
                write!(f, "event localization iteration limit must be nonzero")
            }
            Self::ZeroOccurrenceLimit => write!(f, "event occurrence limit must be nonzero"),
            Self::EmptyEventId => write!(f, "event ID must not be empty"),
            Self::DuplicateEventId(id) => write!(f, "duplicate event ID '{id}'"),
            Self::DuplicateVariableName(name) => {
                write!(f, "event argument name '{name}' is not unique")
            }
            Self::UnknownSymbol { event_id, symbol } => {
                write!(
                    f,
                    "event '{event_id}' refers to undeclared symbol '{symbol}'"
                )
            }
        }
    }
}

impl Error for IvpEventConfigError {}

/// Runtime event-evaluation failures. Event expression evaluation is separate
/// from the solver's RHS/Jacobian counters and never allocates per call.
#[derive(Debug, Clone, PartialEq)]
pub enum IvpEventEvaluationError {
    NonFiniteInput {
        argument: &'static str,
        index: usize,
        value: f64,
    },
    StateDimension {
        expected: usize,
        actual: usize,
    },
    ParameterDimension {
        expected: usize,
        actual: usize,
    },
    EventIndex {
        index: usize,
        count: usize,
    },
    NonFiniteValue {
        event_id: String,
        value: f64,
    },
}

impl fmt::Display for IvpEventEvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInput {
                argument,
                index,
                value,
            } => {
                write!(f, "event {argument}[{index}] is non-finite: {value}")
            }
            Self::StateDimension { expected, actual } => write!(
                f,
                "event state dimension mismatch: expected {expected}, got {actual}"
            ),
            Self::ParameterDimension { expected, actual } => write!(
                f,
                "event parameter dimension mismatch: expected {expected}, got {actual}"
            ),
            Self::EventIndex { index, count } => {
                write!(
                    f,
                    "event index {index} is outside the prepared count {count}"
                )
            }
            Self::NonFiniteValue { event_id, value } => {
                write!(
                    f,
                    "event '{event_id}' evaluated to non-finite value {value}"
                )
            }
        }
    }
}

impl Error for IvpEventEvaluationError {}

struct PreparedEvent {
    id: String,
    direction: IvpEventDirection,
    terminal: bool,
    evaluator: Box<dyn Fn(&[f64]) -> f64 + Send + Sync>,
}

/// Immutable prepared scalar event expressions plus reusable argument/value
/// storage. A set is intended to be owned by one integration session.
pub struct PreparedIvpEvents {
    events: Vec<PreparedEvent>,
    arguments: Vec<f64>,
    values: Vec<f64>,
    state_count: usize,
    parameter_count: usize,
}

/// One localized event occurrence on an accepted numerical trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct IvpEventOccurrence {
    pub id: String,
    pub time: f64,
    pub state: Vec<f64>,
    pub terminal: bool,
}

/// Failures while scanning an accepted step for event crossings.
#[derive(Debug, Clone, PartialEq)]
pub enum IvpEventScanError<E> {
    Uninitialized,
    Evaluation(IvpEventEvaluationError),
    Interpolation(E),
    Localization(IvpEventLocalizationError<IvpEventRootEvaluationError<E>>),
    OccurrenceLimit { limit: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub enum IvpEventRootEvaluationError<E> {
    Event(IvpEventEvaluationError),
    Interpolation(E),
}

impl<E: fmt::Display> fmt::Display for IvpEventRootEvaluationError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Event(error) => error.fmt(formatter),
            Self::Interpolation(error) => write!(formatter, "interpolation failed: {error}"),
        }
    }
}

impl<E: Error + 'static> Error for IvpEventRootEvaluationError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Event(error) => Some(error),
            Self::Interpolation(error) => Some(error),
        }
    }
}

impl<E: fmt::Display> fmt::Display for IvpEventScanError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uninitialized => write!(formatter, "event monitor was not initialized"),
            Self::Evaluation(error) => error.fmt(formatter),
            Self::Interpolation(error) => write!(formatter, "interpolation failed: {error}"),
            Self::Localization(error) => error.fmt(formatter),
            Self::OccurrenceLimit { limit } => {
                write!(formatter, "event occurrence limit ({limit}) was exhausted")
            }
        }
    }
}

impl<E: Error + 'static> Error for IvpEventScanError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            Self::Interpolation(error) => Some(error),
            Self::Localization(error) => Some(error),
            Self::Uninitialized | Self::OccurrenceLimit { .. } => None,
        }
    }
}

/// Reusable event state for one integration attempt. It keeps endpoint values
/// and interpolation scratch across accepted steps; no per-step allocation is
/// needed when no event is crossed.
pub struct IvpEventMonitor {
    prepared: PreparedIvpEvents,
    options: IvpEventOptions,
    parameters: Vec<f64>,
    previous_values: Vec<f64>,
    endpoint_values: Vec<f64>,
    state_scratch: Vec<f64>,
    candidates: Vec<IvpEventOccurrence>,
    occurrences: Vec<IvpEventOccurrence>,
    initialized: bool,
    terminal_hit: bool,
    previous_time: f64,
}

impl IvpEventMonitor {
    pub fn new(
        prepared: PreparedIvpEvents,
        options: IvpEventOptions,
        parameters: &[f64],
        state_dimension: usize,
    ) -> Result<Self, IvpEventEvaluationError> {
        if parameters.len() != prepared.parameter_count {
            return Err(IvpEventEvaluationError::ParameterDimension {
                expected: prepared.parameter_count,
                actual: parameters.len(),
            });
        }
        if state_dimension != prepared.state_count {
            return Err(IvpEventEvaluationError::StateDimension {
                expected: prepared.state_count,
                actual: state_dimension,
            });
        }
        let event_count = prepared.len();
        Ok(Self {
            prepared,
            options,
            parameters: parameters.to_vec(),
            previous_values: vec![0.0; event_count],
            endpoint_values: vec![0.0; event_count],
            state_scratch: vec![0.0; state_dimension],
            candidates: Vec::with_capacity(event_count),
            occurrences: Vec::with_capacity(options.max_occurrences.min(event_count)),
            initialized: false,
            terminal_hit: false,
            previous_time: 0.0,
        })
    }

    pub fn occurrences(&self) -> &[IvpEventOccurrence] {
        &self.occurrences
    }

    pub fn terminal_hit(&self) -> bool {
        self.terminal_hit
    }

    /// Earliest terminal occurrence in integration order from the current
    /// accepted segment, if it stopped the monitor.
    pub fn terminal_occurrence(&self) -> Option<&IvpEventOccurrence> {
        self.occurrences.iter().find(|event| event.terminal)
    }

    pub fn evaluator_backend(&self) -> IvpEventEvaluatorBackend {
        IvpEventEvaluatorBackend::ExprLambdify
    }

    pub fn set_parameters(&mut self, parameters: &[f64]) -> Result<(), IvpEventEvaluationError> {
        if parameters.len() != self.parameters.len() {
            return Err(IvpEventEvaluationError::ParameterDimension {
                expected: self.parameters.len(),
                actual: parameters.len(),
            });
        }
        if let Some((index, &value)) = parameters
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "parameter",
                index,
                value,
            });
        }
        self.parameters.copy_from_slice(parameters);
        Ok(())
    }

    /// Forget all state from a previous integration attempt without
    /// evaluating callbacks. Used before validation so a failed new attempt
    /// cannot expose stale occurrences from an earlier solve.
    pub fn reset_attempt(&mut self) {
        self.occurrences.clear();
        self.candidates.clear();
        self.terminal_hit = false;
        self.initialized = false;
        self.previous_time = 0.0;
    }

    pub fn initialize(&mut self, time: f64, state: &[f64]) -> Result<(), IvpEventEvaluationError> {
        self.reset_attempt();
        self.previous_values
            .copy_from_slice(self.prepared.evaluate_into(time, state, &self.parameters)?);
        self.previous_time = time;
        self.initialized = true;
        Ok(())
    }

    /// Scan one accepted continuous segment. `interpolate` writes the state at
    /// the requested time into its supplied buffer and must not allocate.
    /// Returns true only when this segment contains a terminal event.
    pub fn scan_accepted_segment<E>(
        &mut self,
        endpoint_time: f64,
        endpoint_state: &[f64],
        interpolate: impl FnMut(f64, &mut [f64]) -> Result<(), E>,
    ) -> Result<bool, IvpEventScanError<E>> {
        self.scan_accepted_segment_internal(endpoint_time, endpoint_state, interpolate, None)
    }

    /// Scan an accepted segment while requiring published roots to satisfy a
    /// caller-owned state invariant. If a rounded root lies outside that
    /// invariant, localization continues on the admissible side of the same
    /// event bracket; no state projection is performed.
    pub(crate) fn scan_accepted_segment_with_state_filter<E>(
        &mut self,
        endpoint_time: f64,
        endpoint_state: &[f64],
        mut interpolate: impl FnMut(f64, &mut [f64]) -> Result<(), E>,
        mut state_is_acceptable: impl FnMut(f64, &[f64]) -> bool,
    ) -> Result<bool, IvpEventScanError<E>> {
        self.scan_accepted_segment_internal(
            endpoint_time,
            endpoint_state,
            &mut interpolate,
            Some(&mut state_is_acceptable),
        )
    }

    fn scan_accepted_segment_internal<E>(
        &mut self,
        endpoint_time: f64,
        endpoint_state: &[f64],
        mut interpolate: impl FnMut(f64, &mut [f64]) -> Result<(), E>,
        mut state_is_acceptable: Option<&mut dyn FnMut(f64, &[f64]) -> bool>,
    ) -> Result<bool, IvpEventScanError<E>> {
        if !self.initialized {
            return Err(IvpEventScanError::Uninitialized);
        }
        if self.prepared.is_empty() {
            return Ok(false);
        }
        self.endpoint_values.copy_from_slice(
            self.prepared
                .evaluate_into(endpoint_time, endpoint_state, &self.parameters)
                .map_err(IvpEventScanError::Evaluation)?,
        );
        self.candidates.clear();
        let integration_direction = endpoint_time - self.previous_time;
        for index in 0..self.prepared.len() {
            let (_, direction, terminal) = self.prepared.event(index).expect("index in range");
            let left_value = self.previous_values[index];
            let right_value = self.endpoint_values[index];
            let endpoint_roundoff_root =
                ivp_event_endpoint_roundoff_root(direction, left_value, right_value);
            if !ivp_event_crossed(direction, left_value, right_value) && !endpoint_roundoff_root {
                continue;
            }
            let left_time = self.previous_time;
            let endpoint_acceptable =
                if let Some(state_is_acceptable) = state_is_acceptable.as_deref_mut() {
                    interpolate(endpoint_time, &mut self.state_scratch)
                        .map_err(IvpEventScanError::Interpolation)?;
                    state_is_acceptable(endpoint_time, &self.state_scratch)
                } else if endpoint_roundoff_root {
                    interpolate(endpoint_time, &mut self.state_scratch)
                        .map_err(IvpEventScanError::Interpolation)?;
                    true
                } else {
                    true
                };
            let root_time = if endpoint_roundoff_root && endpoint_acceptable {
                endpoint_time
            } else if let Some(state_is_acceptable) = state_is_acceptable.as_deref_mut() {
                interpolate(left_time, &mut self.state_scratch)
                    .map_err(IvpEventScanError::Interpolation)?;
                let left_acceptable = state_is_acceptable(left_time, &self.state_scratch);
                let root_time = localize_bracketed_ivp_event_with_state_filter(
                    left_time,
                    endpoint_time,
                    left_value,
                    right_value,
                    left_acceptable,
                    endpoint_acceptable,
                    self.options.time_tolerance,
                    self.options.max_localization_iterations,
                    |time| {
                        interpolate(time, &mut self.state_scratch)
                            .map_err(IvpEventRootEvaluationError::Interpolation)?;
                        let event_value = self
                            .prepared
                            .evaluate_one(index, time, &self.state_scratch, &self.parameters)
                            .map_err(IvpEventRootEvaluationError::Event)?;
                        Ok((event_value, state_is_acceptable(time, &self.state_scratch)))
                    },
                )
                .map_err(IvpEventScanError::Localization)?;
                interpolate(root_time, &mut self.state_scratch)
                    .map_err(IvpEventScanError::Interpolation)?;
                root_time
            } else {
                let root_time = localize_bracketed_ivp_event(
                    left_time,
                    endpoint_time,
                    left_value,
                    right_value,
                    self.options.time_tolerance,
                    self.options.max_localization_iterations,
                    |time| {
                        interpolate(time, &mut self.state_scratch)
                            .map_err(IvpEventRootEvaluationError::Interpolation)?;
                        self.prepared
                            .evaluate_one(index, time, &self.state_scratch, &self.parameters)
                            .map_err(IvpEventRootEvaluationError::Event)
                    },
                )
                .map_err(IvpEventScanError::Localization)?;
                interpolate(root_time, &mut self.state_scratch)
                    .map_err(IvpEventScanError::Interpolation)?;
                root_time
            };
            let id = self
                .prepared
                .event(index)
                .expect("index in range")
                .0
                .to_owned();
            self.candidates.push(IvpEventOccurrence {
                id,
                time: root_time,
                state: self.state_scratch.clone(),
                terminal,
            });
        }
        self.candidates.sort_by(|left, right| {
            let ordering = left.time.total_cmp(&right.time);
            if integration_direction >= 0.0 {
                ordering
            } else {
                ordering.reverse()
            }
        });
        let last_candidate = self
            .candidates
            .iter()
            .position(|candidate| candidate.terminal)
            .unwrap_or(self.candidates.len().saturating_sub(1));
        let append_count = if self.candidates.is_empty() {
            0
        } else if let Some(terminal) = self
            .candidates
            .get(last_candidate)
            .filter(|event| event.terminal)
        {
            let mut count = last_candidate + 1;
            while self.candidates.get(count).is_some_and(|candidate| {
                (candidate.time - terminal.time).abs() <= self.options.time_tolerance
            }) {
                count += 1;
            }
            count
        } else {
            self.candidates.len()
        };
        if self.occurrences.len().saturating_add(append_count) > self.options.max_occurrences {
            return Err(IvpEventScanError::OccurrenceLimit {
                limit: self.options.max_occurrences,
            });
        }
        self.terminal_hit = self
            .candidates
            .get(last_candidate)
            .is_some_and(|candidate| candidate.terminal);
        self.occurrences
            .extend(self.candidates.drain(..append_count));
        if !self.terminal_hit {
            self.previous_values.copy_from_slice(&self.endpoint_values);
            self.previous_time = endpoint_time;
        }
        Ok(self.terminal_hit)
    }

    /// Transactionally inspect a rejected solver trial for a terminal event.
    /// The caller must provide an interpolation that is safe for event-only
    /// evaluation; RHS/Jacobian callbacks are not involved. If no acceptable
    /// terminal root is found, event history is restored to the last accepted
    /// endpoint so trial-only/nonterminal crossings are not published.
    pub(crate) fn scan_trial_segment_for_terminal<E>(
        &mut self,
        endpoint_time: f64,
        endpoint_state: &[f64],
        mut interpolate: impl FnMut(f64, &mut [f64]) -> Result<(), E>,
        mut accept_root: impl FnMut(&IvpEventOccurrence) -> bool,
    ) -> Result<bool, IvpEventScanError<E>> {
        let previous_values = self.previous_values.clone();
        let previous_time = self.previous_time;
        let previous_initialized = self.initialized;
        let previous_terminal_hit = self.terminal_hit;
        let previous_occurrences_len = self.occurrences.len();
        let result = self.scan_accepted_segment(endpoint_time, endpoint_state, |time, output| {
            interpolate(time, output)
        });
        match result {
            Ok(true) if self.terminal_occurrence().is_some_and(&mut accept_root) => Ok(true),
            Ok(_) => {
                self.previous_values.copy_from_slice(&previous_values);
                self.previous_time = previous_time;
                self.initialized = previous_initialized;
                self.terminal_hit = previous_terminal_hit;
                self.occurrences.truncate(previous_occurrences_len);
                self.candidates.clear();
                Ok(false)
            }
            Err(error) => {
                self.previous_values.copy_from_slice(&previous_values);
                self.previous_time = previous_time;
                self.initialized = previous_initialized;
                self.terminal_hit = previous_terminal_hit;
                self.occurrences.truncate(previous_occurrences_len);
                self.candidates.clear();
                Err(error)
            }
        }
    }
}

impl PreparedIvpEvents {
    pub fn prepare(
        definitions: Vec<IvpEventDefinition>,
        independent_variable: &str,
        state_names: &[String],
        parameter_names: &[String],
    ) -> Result<Self, IvpEventConfigError> {
        let mut names = Vec::with_capacity(1 + state_names.len() + parameter_names.len());
        names.push(independent_variable.to_owned());
        names.extend(state_names.iter().cloned());
        names.extend(parameter_names.iter().cloned());

        let mut unique_names = HashSet::with_capacity(names.len());
        for name in &names {
            if !unique_names.insert(name.as_str()) {
                return Err(IvpEventConfigError::DuplicateVariableName(name.clone()));
            }
        }

        let mut unique_ids = HashSet::with_capacity(definitions.len());
        let argument_names = names.iter().map(String::as_str).collect::<Vec<_>>();
        let mut events = Vec::with_capacity(definitions.len());
        for definition in definitions {
            if definition.id.trim().is_empty() {
                return Err(IvpEventConfigError::EmptyEventId);
            }
            if !unique_ids.insert(definition.id.clone()) {
                return Err(IvpEventConfigError::DuplicateEventId(definition.id));
            }
            for symbol in definition.expression.all_arguments_are_variables() {
                if !unique_names.contains(symbol.as_str()) {
                    return Err(IvpEventConfigError::UnknownSymbol {
                        event_id: definition.id,
                        symbol,
                    });
                }
            }
            let evaluator = definition
                .expression
                .lambdify_borrowed_thread_safe(&argument_names);
            events.push(PreparedEvent {
                id: definition.id,
                direction: definition.direction,
                terminal: definition.terminal,
                evaluator,
            });
        }

        Ok(Self {
            values: vec![0.0; events.len()],
            events,
            arguments: vec![0.0; names.len()],
            state_count: state_names.len(),
            parameter_count: parameter_names.len(),
        })
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn event(&self, index: usize) -> Option<(&str, IvpEventDirection, bool)> {
        self.events
            .get(index)
            .map(|event| (event.id.as_str(), event.direction, event.terminal))
    }

    /// Evaluate every event into retained storage. The returned slice is
    /// invalidated by the next mutable evaluation; no heap allocation occurs.
    pub fn evaluate_into(
        &mut self,
        time: f64,
        state: &[f64],
        parameters: &[f64],
    ) -> Result<&[f64], IvpEventEvaluationError> {
        if !time.is_finite() {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "time",
                index: 0,
                value: time,
            });
        }
        if state.len() != self.state_count {
            return Err(IvpEventEvaluationError::StateDimension {
                expected: self.state_count,
                actual: state.len(),
            });
        }
        if parameters.len() != self.parameter_count {
            return Err(IvpEventEvaluationError::ParameterDimension {
                expected: self.parameter_count,
                actual: parameters.len(),
            });
        }
        if let Some((index, &value)) = state
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "state",
                index,
                value,
            });
        }
        if let Some((index, &value)) = parameters
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "parameter",
                index,
                value,
            });
        }

        self.arguments[0] = time;
        let state_end = 1 + self.state_count;
        self.arguments[1..state_end].copy_from_slice(state);
        self.arguments[state_end..].copy_from_slice(parameters);
        for (event, value) in self.events.iter().zip(&mut self.values) {
            *value = (event.evaluator)(&self.arguments);
            if !value.is_finite() {
                return Err(IvpEventEvaluationError::NonFiniteValue {
                    event_id: event.id.clone(),
                    value: *value,
                });
            }
        }
        Ok(&self.values)
    }

    /// Evaluate only one selected event during root localization. This avoids
    /// re-running every unrelated event callback at each bisection probe.
    pub fn evaluate_one(
        &mut self,
        index: usize,
        time: f64,
        state: &[f64],
        parameters: &[f64],
    ) -> Result<f64, IvpEventEvaluationError> {
        if index >= self.events.len() {
            return Err(IvpEventEvaluationError::EventIndex {
                index,
                count: self.events.len(),
            });
        }
        if !time.is_finite() {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "time",
                index: 0,
                value: time,
            });
        }
        if state.len() != self.state_count {
            return Err(IvpEventEvaluationError::StateDimension {
                expected: self.state_count,
                actual: state.len(),
            });
        }
        if parameters.len() != self.parameter_count {
            return Err(IvpEventEvaluationError::ParameterDimension {
                expected: self.parameter_count,
                actual: parameters.len(),
            });
        }
        if let Some((state_index, &value)) = state
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "state",
                index: state_index,
                value,
            });
        }
        if let Some((parameter_index, &value)) = parameters
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "parameter",
                index: parameter_index,
                value,
            });
        }
        self.arguments[0] = time;
        let state_end = 1 + self.state_count;
        self.arguments[1..state_end].copy_from_slice(state);
        self.arguments[state_end..].copy_from_slice(parameters);
        let event = &self.events[index];
        let value = (event.evaluator)(&self.arguments);
        if !value.is_finite() {
            return Err(IvpEventEvaluationError::NonFiniteValue {
                event_id: event.id.clone(),
                value,
            });
        }
        Ok(value)
    }
}

/// A bracketed event could not be localized within its configured contract.
#[derive(Debug, Clone, PartialEq)]
pub enum IvpEventLocalizationError<E> {
    InvalidTimeInterval { left: f64, right: f64 },
    InvalidBracket,
    InvalidTimeTolerance(f64),
    ZeroIterationLimit,
    NonFiniteEndpointValue { time: f64, value: f64 },
    NonFiniteInteriorValue { time: f64, value: f64 },
    Evaluation(E),
    IterationLimit { remaining_time_width: f64 },
}

impl<E: fmt::Display> fmt::Display for IvpEventLocalizationError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTimeInterval { left, right } => {
                write!(
                    f,
                    "event localization interval is invalid: [{left}, {right}]"
                )
            }
            Self::InvalidBracket => {
                write!(f, "event localization requires a sign-changing bracket")
            }
            Self::InvalidTimeTolerance(value) => {
                write!(
                    f,
                    "event time tolerance must be positive and finite, got {value}"
                )
            }
            Self::ZeroIterationLimit => write!(f, "event localization iteration limit is zero"),
            Self::NonFiniteEndpointValue { time, value } => {
                write!(
                    f,
                    "event value at bracket endpoint {time} is non-finite: {value}"
                )
            }
            Self::NonFiniteInteriorValue { time, value } => {
                write!(
                    f,
                    "event value at localized time {time} is non-finite: {value}"
                )
            }
            Self::Evaluation(error) => write!(f, "event evaluation failed: {error}"),
            Self::IterationLimit {
                remaining_time_width,
            } => write!(
                f,
                "event localization iteration limit reached with time width {remaining_time_width}"
            ),
        }
    }
}

impl<E: Error + 'static> Error for IvpEventLocalizationError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            _ => None,
        }
    }
}

/// Safeguarded bisection for a finite sign-changing bracket.
///
/// The callback is evaluated only at interior points. It can reuse caller-owned
/// interpolation and event buffers, so localization itself allocates nothing.
pub fn localize_bracketed_ivp_event<E>(
    mut left_time: f64,
    mut right_time: f64,
    mut left_value: f64,
    mut right_value: f64,
    time_tolerance: f64,
    max_iterations: usize,
    mut evaluate: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, IvpEventLocalizationError<E>> {
    if !left_time.is_finite() || !right_time.is_finite() || left_time == right_time {
        return Err(IvpEventLocalizationError::InvalidTimeInterval {
            left: left_time,
            right: right_time,
        });
    }
    if !left_value.is_finite() {
        return Err(IvpEventLocalizationError::NonFiniteEndpointValue {
            time: left_time,
            value: left_value,
        });
    }
    if !right_value.is_finite() {
        return Err(IvpEventLocalizationError::NonFiniteEndpointValue {
            time: right_time,
            value: right_value,
        });
    }
    if !time_tolerance.is_finite() || time_tolerance <= 0.0 {
        return Err(IvpEventLocalizationError::InvalidTimeTolerance(
            time_tolerance,
        ));
    }
    if max_iterations == 0 {
        return Err(IvpEventLocalizationError::ZeroIterationLimit);
    }
    if left_value == 0.0 {
        return Ok(left_time);
    }
    if right_value == 0.0 {
        return Ok(right_time);
    }
    if left_value.is_sign_positive() == right_value.is_sign_positive() {
        return Err(IvpEventLocalizationError::InvalidBracket);
    }

    for _ in 0..max_iterations {
        let width = (right_time - left_time).abs();
        if width <= time_tolerance {
            return Ok(left_time * 0.5 + right_time * 0.5);
        }

        let middle_time = left_time * 0.5 + right_time * 0.5;
        if middle_time == left_time || middle_time == right_time {
            return Ok(if left_value.abs() <= right_value.abs() {
                left_time
            } else {
                right_time
            });
        }
        let middle_value = evaluate(middle_time).map_err(IvpEventLocalizationError::Evaluation)?;
        if !middle_value.is_finite() {
            return Err(IvpEventLocalizationError::NonFiniteInteriorValue {
                time: middle_time,
                value: middle_value,
            });
        }
        if middle_value == 0.0 {
            return Ok(middle_time);
        }
        if middle_value.is_sign_positive() == left_value.is_sign_positive() {
            left_time = middle_time;
            left_value = middle_value;
        } else {
            right_time = middle_time;
            right_value = middle_value;
        }
    }

    Err(IvpEventLocalizationError::IterationLimit {
        remaining_time_width: (right_time - left_time).abs(),
    })
}

/// Localize an event while retaining only states accepted by a caller-owned
/// invariant. The returned time is an actual bracket endpoint, never a
/// projected state. This is used when a terminal event coincides with a hard
/// state boundary and floating-point interpolation rounds the root outward.
fn localize_bracketed_ivp_event_with_state_filter<E>(
    mut left_time: f64,
    mut right_time: f64,
    mut left_value: f64,
    mut right_value: f64,
    mut left_acceptable: bool,
    mut right_acceptable: bool,
    time_tolerance: f64,
    max_iterations: usize,
    mut evaluate: impl FnMut(f64) -> Result<(f64, bool), E>,
) -> Result<f64, IvpEventLocalizationError<E>> {
    if !left_time.is_finite() || !right_time.is_finite() || left_time == right_time {
        return Err(IvpEventLocalizationError::InvalidTimeInterval {
            left: left_time,
            right: right_time,
        });
    }
    if !left_value.is_finite() {
        return Err(IvpEventLocalizationError::NonFiniteEndpointValue {
            time: left_time,
            value: left_value,
        });
    }
    if !right_value.is_finite() {
        return Err(IvpEventLocalizationError::NonFiniteEndpointValue {
            time: right_time,
            value: right_value,
        });
    }
    if !time_tolerance.is_finite() || time_tolerance <= 0.0 {
        return Err(IvpEventLocalizationError::InvalidTimeTolerance(
            time_tolerance,
        ));
    }
    if max_iterations == 0 {
        return Err(IvpEventLocalizationError::ZeroIterationLimit);
    }
    if left_value.is_sign_positive() == right_value.is_sign_positive() {
        return Err(IvpEventLocalizationError::InvalidBracket);
    }

    for _ in 0..max_iterations {
        if (right_time - left_time).abs() <= time_tolerance {
            return match (left_acceptable, right_acceptable) {
                (true, true) => Ok(if left_value.abs() <= right_value.abs() {
                    left_time
                } else {
                    right_time
                }),
                (true, false) => Ok(left_time),
                (false, true) => Ok(right_time),
                (false, false) => Err(IvpEventLocalizationError::InvalidBracket),
            };
        }

        let middle_time = left_time * 0.5 + right_time * 0.5;
        if middle_time == left_time || middle_time == right_time {
            return match (left_acceptable, right_acceptable) {
                (true, true) => Ok(if left_value.abs() <= right_value.abs() {
                    left_time
                } else {
                    right_time
                }),
                (true, false) => Ok(left_time),
                (false, true) => Ok(right_time),
                (false, false) => Err(IvpEventLocalizationError::InvalidBracket),
            };
        }
        let (middle_value, middle_acceptable) =
            evaluate(middle_time).map_err(IvpEventLocalizationError::Evaluation)?;
        if !middle_value.is_finite() {
            return Err(IvpEventLocalizationError::NonFiniteInteriorValue {
                time: middle_time,
                value: middle_value,
            });
        }
        if middle_value.is_sign_positive() == left_value.is_sign_positive() {
            left_time = middle_time;
            left_value = middle_value;
            left_acceptable = middle_acceptable;
        } else {
            right_time = middle_time;
            right_value = middle_value;
            right_acceptable = middle_acceptable;
        }
    }

    Err(IvpEventLocalizationError::IterationLimit {
        remaining_time_width: (right_time - left_time).abs(),
    })
}

/// Whether one accepted step brackets a crossing in the configured direction.
/// A zero at the previous endpoint is not reported again on the next step.
pub fn ivp_event_crossed(direction: IvpEventDirection, before: f64, after: f64) -> bool {
    match direction {
        IvpEventDirection::Rising => before < 0.0 && after >= 0.0,
        IvpEventDirection::Falling => before > 0.0 && after <= 0.0,
        IvpEventDirection::Either => {
            (before < 0.0 && after >= 0.0) || (before > 0.0 && after <= 0.0)
        }
    }
}

fn ivp_event_endpoint_roundoff_root(direction: IvpEventDirection, before: f64, after: f64) -> bool {
    if !before.is_finite() || !after.is_finite() || before == 0.0 {
        return false;
    }
    let directed_approach = match direction {
        IvpEventDirection::Rising => before < 0.0 && after <= 0.0,
        IvpEventDirection::Falling => before > 0.0 && after >= 0.0,
        IvpEventDirection::Either => true,
    };
    directed_approach && after.abs() <= 32.0 * f64::EPSILON * before.abs()
}

#[cfg(test)]
mod tests {
    use super::{
        IvpEventConfigError, IvpEventDefinition, IvpEventDirection, IvpEventEvaluationError,
        IvpEventLocalizationError, IvpEventMonitor, IvpEventOptions, IvpEventScanError,
        PreparedIvpEvents, ivp_event_crossed, localize_bracketed_ivp_event,
    };
    use crate::symbolic::symbolic_engine::Expr;

    #[test]
    fn event_options_and_definitions_are_validated_before_evaluation() {
        assert!(matches!(
            IvpEventOptions::try_new(0.0, 20, 10),
            Err(IvpEventConfigError::InvalidTimeTolerance(_))
        ));
        assert!(matches!(
            IvpEventOptions::try_new(1e-8, 0, 10),
            Err(IvpEventConfigError::ZeroLocalizationIterations)
        ));
        assert!(matches!(
            IvpEventOptions::try_new(1e-8, 20, 0),
            Err(IvpEventConfigError::ZeroOccurrenceLimit)
        ));

        let states = vec!["y".to_owned()];
        let duplicate = vec![
            IvpEventDefinition::new("surface", Expr::Const(1.0), IvpEventDirection::Either, true),
            IvpEventDefinition::new(
                "surface",
                Expr::Const(2.0),
                IvpEventDirection::Either,
                false,
            ),
        ];
        assert!(matches!(
            PreparedIvpEvents::prepare(duplicate, "t", &states, &[]),
            Err(IvpEventConfigError::DuplicateEventId(_))
        ));
        let unknown = vec![IvpEventDefinition::new(
            "unknown",
            Expr::Var("missing".into()),
            IvpEventDirection::Either,
            true,
        )];
        assert!(matches!(
            PreparedIvpEvents::prepare(unknown, "t", &states, &[]),
            Err(IvpEventConfigError::UnknownSymbol { .. })
        ));
    }

    #[test]
    fn prepared_events_reuse_arguments_and_report_nonfinite_values_typed() {
        let definitions = vec![
            IvpEventDefinition::new(
                "surface",
                Expr::parse_expression("t + y + p"),
                IvpEventDirection::Rising,
                true,
            ),
            IvpEventDefinition::new(
                "finite",
                Expr::parse_expression("y"),
                IvpEventDirection::Either,
                false,
            ),
        ];
        let states = vec!["y".to_owned()];
        let parameters = vec!["p".to_owned()];
        let mut events =
            PreparedIvpEvents::prepare(definitions, "t", &states, &parameters).unwrap();
        assert_eq!(
            events.event(0),
            Some(("surface", IvpEventDirection::Rising, true))
        );
        assert_eq!(
            events.evaluate_into(0.25, &[2.0], &[3.0]).unwrap(),
            &[5.25, 2.0]
        );
        assert_eq!(
            events.evaluate_into(0.5, &[1.0], &[2.0]).unwrap(),
            &[3.5, 1.0]
        );
        assert!(matches!(
            events.evaluate_into(0.0, &[f64::INFINITY], &[0.0]),
            Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "state",
                ..
            })
        ));
        assert!(matches!(
            events.evaluate_into(0.0, &[1.0], &[f64::NAN]),
            Err(IvpEventEvaluationError::NonFiniteInput {
                argument: "parameter",
                ..
            })
        ));
    }

    #[test]
    fn event_direction_is_measured_in_integration_order_and_deduplicates_zero_start() {
        assert!(ivp_event_crossed(IvpEventDirection::Rising, -1.0, 0.0));
        assert!(ivp_event_crossed(IvpEventDirection::Falling, 1.0, 0.0));
        assert!(ivp_event_crossed(IvpEventDirection::Either, -1.0, 1.0));
        assert!(!ivp_event_crossed(IvpEventDirection::Rising, 0.0, 1.0));
        assert!(!ivp_event_crossed(IvpEventDirection::Falling, 0.0, -1.0));
    }

    #[test]
    fn endpoint_with_roundoff_level_event_value_is_reported_without_state_adjustment() {
        let definitions = vec![IvpEventDefinition::new(
            "upper",
            Expr::parse_expression("y-1"),
            IvpEventDirection::Rising,
            true,
        )];
        let prepared = PreparedIvpEvents::prepare(definitions, "t", &["y".into()], &[]).unwrap();
        let options = IvpEventOptions::try_new(1e-10, 64, 4).unwrap();
        let mut monitor = IvpEventMonitor::new(prepared, options, &[], 1).unwrap();
        monitor.initialize(0.0, &[0.0]).unwrap();
        let endpoint_state = [1.0 - f64::EPSILON];
        let mut interpolation_calls = 0;

        assert!(
            monitor
                .scan_accepted_segment(0.5, &endpoint_state, |time, output| {
                    interpolation_calls += 1;
                    output[0] = 2.0 * time;
                    Ok::<_, std::convert::Infallible>(())
                })
                .unwrap()
        );
        assert_eq!(interpolation_calls, 1);
        let occurrence = monitor.terminal_occurrence().unwrap();
        assert_eq!(occurrence.time, 0.5);
        assert_eq!(occurrence.state, [1.0]);
    }

    #[test]
    fn safeguarded_localization_finds_forward_and_backward_roots_without_allocations() {
        let mut evaluations = 0;
        let root = localize_bracketed_ivp_event(0.0, 1.0, -0.3, 0.7, 1e-8, 64, |time| {
            evaluations += 1;
            Ok::<_, ()>(time - 0.3)
        })
        .unwrap();
        assert!((root - 0.3).abs() <= 1e-8);
        assert!(evaluations <= 32);

        let reverse = localize_bracketed_ivp_event(1.0, 0.0, 0.7, -0.3, 1e-8, 64, |time| {
            Ok::<_, ()>(time - 0.3)
        })
        .unwrap();
        assert!((reverse - 0.3).abs() <= 1e-8);
        assert!(matches!(
            localize_bracketed_ivp_event(0.0, 1.0, 1.0, 2.0, 1e-8, 10, |_| Ok::<_, ()>(1.5)),
            Err(IvpEventLocalizationError::InvalidBracket)
        ));
        assert!(matches!(
            localize_bracketed_ivp_event(0.0, 1.0, -1.0, 1.0, 1e-15, 1, |_| Ok::<_, ()>(0.1)),
            Err(IvpEventLocalizationError::IterationLimit { .. })
        ));
        assert!(matches!(
            localize_bracketed_ivp_event(0.0, 1.0, -1.0, 1.0, 1e-8, 10, |_| {
                Ok::<_, ()>(f64::NAN)
            }),
            Err(IvpEventLocalizationError::NonFiniteInteriorValue { .. })
        ));
    }

    fn prepared_monitor(events: Vec<IvpEventDefinition>, limit: usize) -> IvpEventMonitor {
        let prepared = PreparedIvpEvents::prepare(events, "t", &["y".to_owned()], &[]).unwrap();
        IvpEventMonitor::new(
            prepared,
            IvpEventOptions::try_new(1e-10, 64, limit).unwrap(),
            &[],
            1,
        )
        .unwrap()
    }

    #[test]
    fn monitor_localizes_terminal_hit_and_stops_before_later_crossing() {
        let mut monitor = prepared_monitor(
            vec![
                IvpEventDefinition::new(
                    "late",
                    Expr::parse_expression("y - 0.8"),
                    IvpEventDirection::Rising,
                    false,
                ),
                IvpEventDefinition::new(
                    "stop",
                    Expr::parse_expression("y - 0.4"),
                    IvpEventDirection::Rising,
                    true,
                ),
            ],
            4,
        );
        monitor.initialize(0.0, &[0.0]).unwrap();
        let stopped = monitor
            .scan_accepted_segment(1.0, &[1.0], |time, output| {
                output[0] = time;
                Ok::<_, ()>(())
            })
            .unwrap();
        assert!(stopped);
        assert_eq!(monitor.occurrences().len(), 1);
        assert_eq!(monitor.occurrences()[0].id, "stop");
        assert!((monitor.occurrences()[0].time - 0.4).abs() <= 1e-10);
        assert!((monitor.occurrences()[0].state[0] - 0.4).abs() <= 1e-10);
    }

    #[test]
    fn monitor_keeps_all_events_simultaneous_with_earliest_terminal_root() {
        let mut monitor = prepared_monitor(
            vec![
                IvpEventDefinition::new(
                    "declared_first",
                    Expr::parse_expression("y - 0.5"),
                    IvpEventDirection::Rising,
                    false,
                ),
                IvpEventDefinition::new(
                    "terminal_later",
                    Expr::parse_expression("y - 0.50000000005"),
                    IvpEventDirection::Rising,
                    true,
                ),
                IvpEventDefinition::new(
                    "terminal_earlier",
                    Expr::parse_expression("2*y - 1"),
                    IvpEventDirection::Rising,
                    true,
                ),
                IvpEventDefinition::new(
                    "declared_last",
                    Expr::parse_expression("y - 0.5"),
                    IvpEventDirection::Rising,
                    false,
                ),
            ],
            4,
        );
        monitor.initialize(0.0, &[0.0]).unwrap();
        assert!(
            monitor
                .scan_accepted_segment(1.0, &[1.0], |time, output| {
                    output[0] = time;
                    Ok::<_, ()>(())
                })
                .unwrap()
        );

        let occurrences = monitor.occurrences();
        assert_eq!(occurrences.len(), 4);
        assert_eq!(
            occurrences
                .iter()
                .map(|event| event.id.as_str())
                .collect::<Vec<_>>(),
            [
                "declared_first",
                "terminal_earlier",
                "declared_last",
                "terminal_later"
            ]
        );
        assert!(
            occurrences
                .iter()
                .all(|event| (event.time - 0.5).abs() <= 1e-10)
        );
        assert_eq!(
            monitor.terminal_occurrence().unwrap().id,
            "terminal_earlier"
        );
    }

    #[test]
    fn monitor_supports_reverse_direction_and_reports_occurrence_limit() {
        let definitions = || {
            vec![IvpEventDefinition::new(
                "root",
                Expr::parse_expression("y - 0.5"),
                IvpEventDirection::Falling,
                false,
            )]
        };
        let mut reverse = prepared_monitor(definitions(), 1);
        reverse.initialize(1.0, &[1.0]).unwrap();
        assert!(
            !reverse
                .scan_accepted_segment(0.0, &[0.0], |time, output| {
                    output[0] = time;
                    Ok::<_, ()>(())
                })
                .unwrap()
        );
        assert_eq!(reverse.occurrences()[0].id, "root");
        assert!((reverse.occurrences()[0].time - 0.5).abs() <= 1e-10);

        let mut limited = prepared_monitor(
            vec![
                IvpEventDefinition::new(
                    "first",
                    Expr::parse_expression("y - 0.3"),
                    IvpEventDirection::Rising,
                    false,
                ),
                IvpEventDefinition::new(
                    "second",
                    Expr::parse_expression("y - 0.7"),
                    IvpEventDirection::Rising,
                    false,
                ),
            ],
            1,
        );
        limited.initialize(0.0, &[0.0]).unwrap();
        assert!(matches!(
            limited.scan_accepted_segment(1.0, &[1.0], |time, output| {
                output[0] = time;
                Ok::<_, ()>(())
            }),
            Err(IvpEventScanError::OccurrenceLimit { limit: 1 })
        ));
    }

    #[test]
    fn monitor_deduplicates_endpoint_zero_and_rearms_after_departure() {
        let mut initial_zero = prepared_monitor(
            vec![IvpEventDefinition::new(
                "initial",
                Expr::parse_expression("y"),
                IvpEventDirection::Rising,
                false,
            )],
            2,
        );
        initial_zero.initialize(0.0, &[0.0]).unwrap();
        assert!(
            !initial_zero
                .scan_accepted_segment(1.0, &[1.0], |time, output| {
                    output[0] = time;
                    Ok::<_, ()>(())
                })
                .unwrap()
        );
        assert!(initial_zero.occurrences().is_empty());

        let mut monitor = prepared_monitor(
            vec![IvpEventDefinition::new(
                "root",
                Expr::parse_expression("y"),
                IvpEventDirection::Rising,
                false,
            )],
            4,
        );
        monitor.initialize(0.0, &[-1.0]).unwrap();

        assert!(
            !monitor
                .scan_accepted_segment(1.0, &[0.0], |time, output| {
                    output[0] = time - 1.0;
                    Ok::<_, ()>(())
                })
                .unwrap()
        );
        assert_eq!(monitor.occurrences().len(), 1);
        assert_eq!(monitor.occurrences()[0].time, 1.0);

        assert!(
            !monitor
                .scan_accepted_segment(2.0, &[1.0], |time, output| {
                    output[0] = time - 1.0;
                    Ok::<_, ()>(())
                })
                .unwrap()
        );
        assert_eq!(
            monitor.occurrences().len(),
            1,
            "departure must not retrigger"
        );

        assert!(
            !monitor
                .scan_accepted_segment(3.0, &[-1.0], |time, output| {
                    output[0] = 1.0 - 2.0 * (time - 2.0);
                    Ok::<_, ()>(())
                })
                .unwrap()
        );
        assert_eq!(monitor.occurrences().len(), 1);

        assert!(
            !monitor
                .scan_accepted_segment(4.0, &[0.0], |time, output| {
                    output[0] = time - 4.0;
                    Ok::<_, ()>(())
                })
                .unwrap()
        );
        assert_eq!(monitor.occurrences().len(), 2);
        assert_eq!(monitor.occurrences()[1].time, 4.0);
    }
}

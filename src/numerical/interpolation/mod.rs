//! Interpolation and extrapolation utilities shared by numerical solvers.

pub mod inter_n_extrapolate;
pub mod nordsieck_dense_history;
pub mod ppoly;
pub mod trajectory_normalization;
pub mod trajectory_sampling;

/// Compatibility module name retained for existing callers.
pub use ppoly as PPoly;

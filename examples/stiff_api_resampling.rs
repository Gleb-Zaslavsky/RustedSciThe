//! Native BDF output sampling and explicit post-solve trajectory normalization.
//!
//! Run with `cargo run --example stiff_api_resampling`.
//! Solver-native sampling evaluates BDF's dense Nordsieck polynomial on the
//! requested grid. The optional normalization below operates only on the
//! already materialized samples; it is not a replacement for native sampling.

use RustedSciThe::numerical::StiffAPI::{StiffPreset, StiffSolverRequest, bdf::BdfSolverOptions};
use RustedSciThe::numerical::interpolation::trajectory_normalization::{
    DownsamplePolicy, normalize_trajectory,
};
use RustedSciThe::numerical::interpolation::trajectory_sampling::SampleGrid;
use RustedSciThe::symbolic::symbolic_engine::Expr;
use nalgebra::DVector;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let native_grid = SampleGrid::uniform(0.0, 1.0, 101)?;
    let options = BdfSolverOptions::for_bdf(
        vec![Expr::parse_expression("-rate*y")],
        vec!["y".into()],
        "t".into(),
        0.0,
        DVector::from_element(1, 1.0),
        1.0,
        0.05,
        1e-8,
        1e-10,
        None,
        false,
        Some(0.01),
    )
    .with_equation_parameters(vec!["rate".into()])
    .with_equation_parameter_values(DVector::from_element(1, 2.0))
    .try_with_sample_grid(native_grid)?;

    let mut prepared =
        StiffSolverRequest::Bdf { options }.prepare(Some(&StiffPreset::solve_1d()))?;
    prepared.try_solve()?;
    let (times, states) = prepared
        .as_bdf()
        .expect("request selected BDF")
        .sampled_result_ref()
        .expect("native sample grid was configured");
    assert_eq!(times.len(), 101);

    // A fixed-size training/export set can be obtained from the sampled output.
    // Curvature-aware reduction retains the endpoints and favors changing areas.
    let normalized =
        normalize_trajectory(times.as_slice(), states, 21, DownsamplePolicy::Curvature)?;
    assert_eq!(normalized.times().len(), 21);
    let end_value = normalized.states()[(20, 0)];
    let exact = (-2.0_f64).exp();
    assert!((end_value - exact).abs() < 3e-7);

    println!(
        "BDF native samples={} -> normalized samples={} ({:?}); y(1)={end_value:.10e}, exact={exact:.10e}",
        times.len(),
        normalized.times().len(),
        normalized.operation()
    );
    Ok(())
}

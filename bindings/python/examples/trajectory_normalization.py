"""Normalize a materialized multivariate trajectory for downstream datasets."""

import numpy as np

from rustedscithe import normalize_trajectory


def main() -> None:
    # A nonuniformly sampled two-state trajectory with a sharp transient.
    times = np.array([0.0, 0.1, 0.18, 0.3, 0.5, 0.72, 1.0], dtype=np.float64)
    states = np.column_stack((np.exp(-times), np.array([0.0, 0.0, 0.2, 1.0, 0.1, 0.0, 0.0])))

    uniform = normalize_trajectory(times, states, target_count=17)
    curvature = normalize_trajectory(
        times, states, target_count=4, downsample="curvature",
    )
    gradient = normalize_trajectory(
        times, states, target_count=4, downsample="gradient_aware",
    )

    print(f"upsampling: {uniform!r}")
    print(f"  array shape: {uniform.states_array().shape}")
    print(f"curvature-aware reduction: {curvature!r}")
    print(f"  retained times: {curvature.times()}")
    print(f"gradient-aware reduction: {gradient!r}")
    print(f"  retained times: {gradient.times()}")


if __name__ == "__main__":
    main()

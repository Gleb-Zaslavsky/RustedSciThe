"""Demonstrate solver-native or explicit sampled output across StiffAPI."""

from __future__ import annotations

from rustedscithe import Expr, StiffSolverRequest


def main() -> None:
    y = Expr.variable("sample_y")
    common = (["sample_y"], "t", [1.0], 0.0, 1.0, 0.05)

    bdf = StiffSolverRequest.bdf(
        [-y], *common, sample_count=21
    ).prepare().solve()
    assert len(bdf.sampled_times()) == 21
    print(f"BDF native Nordsieck samples: {len(bdf.sampled_times())}")

    lsode2 = StiffSolverRequest.lsode2(
        [-y], *common, sample_count=21
    ).prepare().solve()
    assert len(lsode2.sampled_times()) == 21
    print(f"LSODE2 native Nordsieck samples: {len(lsode2.sampled_times())}")

    radau = StiffSolverRequest.radau(
        [-y], *common, output="sampled", sample_count=21
    ).prepare().solve()
    times, states = radau.trajectory_arrays()
    assert times.shape == (21,) and states.shape == (21, 1)
    print(f"Radau collocation samples: {len(times)}")

    backward_euler = StiffSolverRequest.backward_euler(
        [-y], ["sample_y"], "t", [1.0], 0.0, 1.0, h=0.01
    ).prepare().solve()
    times, states = backward_euler.resample_uniform(21)
    assert times.shape == (21,) and states.shape == (21, 1)
    print(f"Backward Euler piecewise-linear samples: {len(times)}")


if __name__ == "__main__":
    main()

"""Localized scalar events through the StiffAPI event-capable routes."""

from rustedscithe import (
    Expr,
    IvpEvent,
    IvpEventOptions,
    StiffPreset,
    StiffSolverRequest,
)


def main() -> None:
    event = IvpEvent("threshold", Expr.parse("y - 0.4"), "rising", terminal=True)
    event_options = IvpEventOptions(time_tolerance=1e-10)

    request = StiffSolverRequest.radau(
        [Expr.parse("1")], ["y"], "t", [0.0], 0.0, 1.0, 0.5, output="dense"
    )
    prepared = request.prepare(StiffPreset.solve_1d())
    prepared.try_set_events([event], event_options)
    result = prepared.solve()
    print(f"Radau stopped at t={result.final_time:.10g}, y={result.final_state[0]:.10g}")
    for occurrence in prepared.event_occurrences or []:
        print(
            f"event={occurrence.id}, time={occurrence.time:.10g}, "
            f"state={occurrence.state}, terminal={occurrence.terminal}"
        )

    # Native LSODE2 uses its accepted-step Nordsieck interpolant. A terminal
    # root is diagnostic output, not a restartable multistep history.
    lsode2_request = StiffSolverRequest.lsode2(
        [Expr.parse("-y")], ["y"], "t", [1.0], 0.0, 2.0, 0.2
    )
    lsode2 = lsode2_request.prepare(StiffPreset.solve_1d())
    lsode2.try_set_events(
        [IvpEvent("threshold", Expr.parse("y - 0.4"), "falling", terminal=True)],
        event_options,
    )
    lsode2_result = lsode2.solve()
    print(
        "LSODE2 stopped at "
        f"t={lsode2_result.final_time:.10g}, y={lsode2_result.final_state[0]:.10g}; "
        f"status={lsode2_result.status}"
    )

    # BDF also localizes on its accepted Nordsieck segment. Like LSODE2, its
    # internal history is ahead of an interior terminal root; restart afresh.
    bdf = StiffSolverRequest.bdf(
        [Expr.parse("-y")], ["y"], "t", [1.0], 0.0, 2.0, 0.05
    ).prepare(StiffPreset.solve_1d())
    bdf.try_set_events(
        [IvpEvent("half_level", Expr.parse("y - 0.5"), "falling", terminal=True)],
        event_options,
    )
    bdf_result = bdf.solve()
    print(
        f"BDF stopped at t={bdf_result.times()[-1]:.10g}, "
        f"y={bdf_result.states()[-1][0]:.10g}; status={bdf_result.status}"
    )


if __name__ == "__main__":
    main()

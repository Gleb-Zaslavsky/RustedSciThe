"""Demonstrate hard state bounds on a prepared stiff-solver route."""

from rustedscithe import Expr, StiffSolverRequest


request = StiffSolverRequest.bdf(
    [Expr.parse("-y")],
    ["y"],
    "t",
    [1.0],
    0.0,
    0.1,
    0.01,
)
prepared = request.prepare(lower_bounds=[0.0], upper_bounds=[1.0])
solution = prepared.solve()
print(f"y(0.1) = {solution.states()[-1][0]:.8f}")

![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Baekdegil/nonogram-solver-01-run-20261202-entry/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Baekdegil/nonogram-solver-01-run-20261202-entry/reward.svg)

# Nonogram Solver

Entry for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202).

A single-file Node 22 solver (`main.ts`): exact line solving by dynamic
programming to a fixed point, then depth-first search branching on the
unsolved line with the fewest feasible placements, with targeted probing of
tight lines. Deterministic — fixed scan order, work counted in line solves,
never the clock — and it answers all 10 instances of a set in one run within
the 60-second budget.

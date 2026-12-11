# Changelog

## 0.1.3
- Fix: with `sum_partials=True` and matrices that differ, the transpose term of the gradient
  (`_computeUsum`) used `Pv[-1] + Pv[-1]Pv[-2] + ...` instead of `P^T`. It only enters the gradient
  of `Y`, so results with `sym=True` (default, `NodeEmbedding`, GDynaDist) are unchanged; results with
  `sym=False` and time-varying matrices change.
- Fix: `NodeEmbedding` passed `η = eta` to `CreateEmbedding`, whose argument is `eta`,
  so every call raised `TypeError`.
- Fix: `NodeEmbedding` no longer divides by zero for isolated nodes (degree 0 is set to 1
  before computing D^{-1}A; their row of P stays empty). Other degrees are unchanged,
  so weighted graphs with degrees < 1 are still normalized correctly.

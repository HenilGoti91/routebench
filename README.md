# RouteBench

RouteBench is a reproducible research benchmark for single-route last-mile delivery
sequencing. It compares nearest-neighbour routing, nearest-neighbour with 2-opt,
and Google OR-Tools RoutingModel on the same validated route instances.

The interactive lab uses real OSM road geography for Ahmedabad and clearly
labelled simulated delivery scenarios. The roads and snapped points are real;
depot and stop orders are hypothetical. The lab does not represent actual
Swiggy, Zomato, Amazon, or live traffic operations.

## Status

Milestones 0 through 9 are implemented. The small Amazon sample has been audited,
the toy benchmark has been run, and the UI reads saved benchmark and audit files.
No Amazon benchmark result or exact optimum is claimed.

Current supported scope:

- Unconstrained, single-route sequencing
- Finite, non-negative, source-provided cost matrices
- Open or fixed-end route modes
- Nearest-neighbour, directed 2-opt, Held-Karp, and OR-Tools
- A local synthetic route and the audited Amazon sample adapter

Unsupported first-version scope:

- Capacity, package dimensions, and time windows
- Live routing or geocoded coordinates
- Multi-vehicle assignment
- Claims that a supplied Amazon sequence is optimal

## Installation

```bash
python -m pip install -e ".[dev]"
```

## Local validation

```bash
pytest
ruff check .
```

## Commands

```bash
python -m routebench.cli audit-data --input PATH
python -m routebench.cli benchmark --config configs/smoke.yaml
python -m routebench.cli analyze-results --input results/benchmark.json
streamlit run src/routebench/ui/app.py
```

## Data policy

Raw datasets are not committed here unless licence and size permit. The software
licence does not automatically licence third-party datasets.

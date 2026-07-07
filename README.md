# 40.018 Final Project Submission README

This archive contains only the files required by the project brief:

1. `Report.pdf` - final project report.
2. `instance_data.xlsx` - Excel spreadsheet containing the data for the problem.
3. `code/` - code files for the metaheuristics, with documentation/instructions to reproduce or check results.

## 1. Report

`Report.pdf` is the final written report. It covers:

- problem background and MDVRPTW formulation;
- data and preprocessing;
- Simulated Annealing as the main customized metaheuristic;
- Local Search and Gurobi benchmarks;
- final results, sensitivity analysis, insights, citations, and group contributions.

## 2. Excel data file

`instance_data.xlsx` is the required Excel spreadsheet. It contains:

- modelling assumptions;
- cluster/depot/team data;
- travel-time matrices;
- best live schedule.

Detailed experiment records and summary outputs are provided separately in
`code/results/`, which is the source used for the numerical tables in the
report.

## 3. Code folder

`code/` contains only the files needed to understand, run, and check the implemented algorithms.

Important contents:

- `code/src/dengue_routing/` - main implementation:
  - route evaluator;
  - greedy constructors;
  - neighbourhood operators;
  - Local Search;
  - Simulated Annealing;
  - Gurobi exact solver.
- `code/scripts/` - runnable scripts:
  - `build_instances.py`;
  - `run_greedy.py`;
  - `run_local_search.py`;
  - `run_sa.py`;
  - `run_final_experiments.py`;
  - `run_sensitivity.py`;
  - `run_gurobi.py`;
  - `smoke_test_gurobi.py`;
  - `summarize_results.py`.
- `code/config/` - experiment and modelling parameters.
- `code/data/` - raw and processed input data used by the scripts.
- `code/results/` - saved result CSV/JSON files used by the report.
- `code/tests/` - unit tests.
- `code/requirements.txt` - Python dependencies.

## Quick verification

Open a terminal inside `code/` and run:

```bash
python -m pip install -r requirements.txt
python scripts/build_instances.py
python -m unittest discover -s tests -v
python scripts/summarize_results.py
```

Expected result:

- five processed instances are rebuilt;
- all unit tests pass;
- final and sensitivity summary CSV files are regenerated in `code/results/`.

## Optional reruns

To rerun the full heuristic experiments:

```bash
python scripts/run_final_experiments.py
python scripts/run_sensitivity.py
```

These take longer than the quick verification.

## Gurobi note

The exact MILP benchmark uses Gurobi. Rerunning `run_gurobi.py` or `smoke_test_gurobi.py` requires a valid Gurobi licence. Saved Gurobi benchmark JSON files are already included in `code/results/`.

# Dengue Inspection Routing

A route-planning project for dengue inspection teams, modelled as a multi-depot vehicle routing problem with time windows. It uses public dengue cluster and depot data to build instances, generate inspection schedules, and compare optimisation methods.

## The problem

Inspection teams start from different depots and must visit dengue clusters within priority and shift constraints. The project evaluates how to assign and order visits while reducing travel time and respecting the model's feasibility rules.

## Approach

- Build five instances from live and historical cluster data, ranging from 17 to 151 clusters.
- Construct initial routes with nearest-depot and priority-first heuristics.
- Improve routes using local search and simulated annealing, assessed by a shared route evaluator.
- Compare selected instances with a Gurobi mixed-integer programming benchmark and run sensitivity experiments.

## Results

The saved experiment summary reports feasible solutions in all **200 heuristic runs** (five instances, four method combinations and ten runs each). For the 17-cluster instance, the best recorded objective was **149.7565** for both local search and simulated annealing under the listed configurations. These are results for the project’s model and assumptions, not measured operational outcomes.

The Gurobi run on the 17-cluster instance reached its 60-second time limit with an incumbent objective of **150.565** and a reported **20.6% MIP gap**; it did not prove optimality. Full run-level results and configuration details are available in [code/results](code/results) and [Report.pdf](Report.pdf).

## My contribution

I developed the problem formulation, helped structure the data pipeline, integrated the exact benchmark outputs with the experiment summaries, and prepared the workbook and final submission. This was a three-person university project; the report details each team member’s contribution.

## Run and verify

From the `code/` directory:

```bash
python -m pip install -r requirements.txt
python scripts/build_instances.py
python -m unittest discover -s tests -v
python scripts/summarize_results.py
```

These commands rebuild five processed instances, run the unit tests and regenerate the result summaries. The full experiments take longer:

```bash
python scripts/run_final_experiments.py
python scripts/run_sensitivity.py
```

The Gurobi benchmark scripts require a valid licence. Saved benchmark outputs are included for inspection.

## Repository guide

- [Report.pdf](Report.pdf) — formulation, experiments, results and contributions.
- [instance_data.xlsx](instance_data.xlsx) — assumptions, cluster and team data, travel-time matrices and the best live schedule.
- [code/src/dengue_routing](code/src/dengue_routing) — evaluator, constructors, neighbourhoods, heuristics and exact solver.
- [code/scripts](code/scripts) — instance generation, experiments and summaries.
- [code/tests](code/tests) and [code/results](code/results) — verification and saved experimental outputs.

**Tools:** Python, NumPy, Gurobi, geospatial data and Excel.  
**Context:** Singapore University of Technology and Design, 40.018 Metaheuristic Optimisation.

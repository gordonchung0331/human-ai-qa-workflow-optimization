# Optimizing Human–AI Question-Answering Workflows

A two-stage mixed-integer linear programming (MILP) model that assigns one
candidate workflow to each question-answering task, balancing answer quality
against budget, human-review capacity, deadlines, and the risk of releasing an
invalid answer.

This repository contains the optimization and baseline code from a group
project for **IEDA3010 Prescriptive Analytics** at The Hong Kong University of
Science and Technology (HKUST). It is an academic simulation study based on
HotpotQA questions — not a deployed commercial system.

**My contribution:** I implemented the optimization model in
[`optimize.py`](optimize.py). The workflow coefficients, simulation setup, and
project report were produced by the group.

## Problem setup

- **200 HotpotQA questions** (tasks), each assigned exactly one workflow.
- **42 candidate workflows** per task, including `W00`, a zero-cost
  safe-termination option.
- **25,200 coefficient records** (200 tasks × 42 workflows × 3 scenarios).
  Each record gives the probabilities of a valid release (`q`), an invalid
  release (`r`), and safe termination (`z`), plus expected/maximum cost,
  expected/maximum human-review minutes, maximum completion time, and
  eligibility.
- **3 scenarios** in [`data/scenarios.json`](data/scenarios.json):

  | Scenario     | Budget | Human capacity (min) | Risk limit | Deadline (min) |
  |--------------|-------:|---------------------:|-----------:|---------------:|
  | Conservative |  1,500 |                  200 |         10 |             10 |
  | Base         |  2,000 |                  300 |          5 |             10 |
  | Optimistic   |  2,500 |                  400 |          3 |             10 |

## Model

The optimizer solves two MILPs in sequence (Python, PuLP, CBC solver):

1. **Primary stage** — maximize expected valid answer releases
   (sum of `q` over chosen workflows).
2. **Secondary stage** — minimize expected cost while preserving the primary
   objective value (within a small epsilon).

Both stages are subject to:

- exactly one workflow per task;
- total reserved (maximum) cost within budget;
- total reserved human-review minutes within capacity;
- expected invalid releases within the risk limit;
- only eligible workflows whose maximum completion time meets the deadline.

The code validates the input data extensively before solving (row counts,
uniqueness, `q + r + z = 1`, probability and resource bounds, `W00`
safe-termination rules) and reports solver status, best bound, and optimality
gap for each stage, explicitly distinguishing a feasible incumbent from a
proven optimum.

## Baselines

[`baseline.py`](baseline.py) evaluates three greedy routing policies under the
same constraints, for all three scenarios:

- **Cheapest-first** — prefer workflows whose first action is cheapest.
- **Best-model-first** — prefer workflows whose first action has the highest
  validity.
- **Random routing** — shuffled ordering, 30 seeded repetitions per scenario.

Each policy walks tasks in a fixed order and picks the first ranked workflow
that still fits the remaining budget, human capacity, and risk limit, falling
back to `W00` when nothing fits. Every run is checked for feasibility.

In the group's simulation, the optimized assignment achieved a **35.82% valid
answer release rate**, versus **32.88%** for the best-model-first baseline
(+2.94 percentage points). These are group simulation results under the
study's assumptions, not production performance figures.

## Solver time limit and optimality

CBC is given a time limit per stage (`TIME_LIMIT_SECONDS` in `optimize.py`,
currently 300 seconds per stage). In repeated runs, the solver did **not**
prove a globally optimal solution within the time limit: it returns a feasible
incumbent together with a best bound and optimality gap, and the script labels
the result `FEASIBLE_NOT_PROVEN_OPTIMAL` in that case. Results from this code
should therefore be described as high-quality feasible solutions, not proven
optima.

## Repository structure

```
.
├── optimize.py                  # Two-stage MILP optimizer
├── baseline.py                  # Greedy baseline policies
├── requirements.txt
├── data/
│   ├── tasks.jsonl              # 200 tasks with deadlines
│   ├── workflow_coefficients.csv# 25,200 coefficient records
│   ├── scenarios.json           # Conservative / Base / Optimistic
│   └── task_id_mapping.csv      # Q001–Q200 → original HotpotQA IDs
└── results/                     # Generated outputs (git-ignored)
```

## Running

Requires Python 3.10+ and PuLP 2.x (PuLP 4.x changed the API this code uses).

```bash
pip install -r requirements.txt

# Optimizer (default scenario: Optimistic)
python optimize.py
python optimize.py --scenario Base
python optimize.py --scenario Conservative

# Baselines: 96 runs (3 scenarios × 2 deterministic policies
# + 30 random-routing repetitions each); takes a few minutes
python baseline.py
```

Outputs are written to `results/` (assignments CSV, summary JSON, and CBC
solver logs for the optimizer; per-run assignments and comparison tables under
`results/baselines/` for the baselines).

## Author

Gordon Chung — BEng Decision Analytics, HKUST.

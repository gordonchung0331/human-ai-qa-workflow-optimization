
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results") / "baselines"

COEFFICIENT_FILE = DATA_DIR / "workflow_coefficients.csv"
TASK_FILE = DATA_DIR / "tasks.jsonl"
SCENARIO_FILE = DATA_DIR / "scenarios.json"

RANDOM_REPETITIONS = 30
RANDOM_SEED = 42

POLICIES = [
    "Cheapest-first",
    "Best-model-first",
    "Random routing"
]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND CLEAN DATA
# ============================================================

df = pd.read_csv(COEFFICIENT_FILE)
tasks = pd.read_json(TASK_FILE, lines=True)

with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
    scenarios = json.load(f)

numeric_cols = [
    "q", "r", "z",
    "expected_cost", "max_cost",
    "expected_human_minutes", "max_human_minutes",
    "max_time_minutes", "first_action_cost",
    "first_action_validity"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="raise")

eligibility_map = {
    "1": 1, "true": 1, "yes": 1, "t": 1,
    "0": 0, "false": 0, "no": 0, "f": 0
}

df["eligible"] = (
    df["eligible"].astype(str).str.strip().str.lower()
    .map(eligibility_map)
)

if df["eligible"].isna().any():
    raise ValueError("Unknown values found in eligible column.")

df["eligible"] = df["eligible"].astype(int)

# Normalize IDs and labels
for col in ["scenario_id", "task_id", "workflow_id", "first_action"]:
    df[col] = df[col].astype(str).str.strip()

tasks["task_id"] = tasks["task_id"].astype(str).str.strip()
tasks["deadline_minutes"] = pd.to_numeric(
    tasks["deadline_minutes"], errors="raise"
)

# Basic data checks
key_cols = ["scenario_id", "task_id", "workflow_id"]

if df.duplicated(key_cols).any():
    raise ValueError("Duplicate scenario-task-workflow records found.")

if not np.allclose(df["q"] + df["r"] + df["z"], 1, atol=1e-9):
    raise ValueError("Some rows do not satisfy q + r + z = 1.")

if not df["first_action_validity"].between(0, 1).all():
    raise ValueError("first_action_validity must be between 0 and 1.")

if not df["eligible"].isin([0, 1]).all():
    raise ValueError("eligible must contain only 0 or 1.")

print("Input data loaded successfully.")
print("Coefficient rows:", len(df))
print("Task records:", len(tasks))


# ============================================================
# 3. CHECK W00
# ============================================================

resource_cols = [
    "expected_cost", "max_cost",
    "expected_human_minutes", "max_human_minutes",
    "max_time_minutes"
]

w00 = df[df["workflow_id"] == "W00"]

if w00.empty:
    raise ValueError("W00 is missing from the coefficient file.")

w00_valid = (
    (w00["q"] == 0).all()
    and (w00["r"] == 0).all()
    and (w00["z"] == 1).all()
    and (w00[resource_cols] == 0).all().all()
    and (w00["eligible"] == 1).all()
)

if not w00_valid:
    raise ValueError("W00 does not satisfy the safe-termination rules.")


# ============================================================
# 4. BASELINE WORKFLOW RANKING
# ============================================================

def rank_workflows(candidates, policy, rng=None):
    """
    Rank non-W00 workflows for one task.

    Cheapest-first:
      1. First-action groups by first_action_cost ascending.
      2. Within each group: expected_cost ascending,
         q descending, workflow_id ascending.

    Best-model-first:
      1. First-action groups by first_action_validity descending.
      2. Within each group: q descending,
         expected_cost ascending, workflow_id ascending.

    Random routing:
      Shuffle first-action groups and workflows within groups.
    """

    candidates = candidates[
        candidates["workflow_id"] != "W00"
    ].copy()

    if candidates.empty:
        return []

    groups = []

    for action, group in candidates.groupby(
        "first_action", sort=True
    ):
        # Each first action should have one consistent
        # cost and validity value within a task.
        if group["first_action_cost"].nunique() != 1:
            raise ValueError(
                f"Inconsistent first_action_cost for {action}"
            )

        if group["first_action_validity"].nunique() != 1:
            raise ValueError(
                f"Inconsistent first_action_validity for {action}"
            )

        action_cost = float(group["first_action_cost"].iloc[0])
        action_validity = float(
            group["first_action_validity"].iloc[0]
        )

        groups.append({
            "action": action,
            "cost": action_cost,
            "validity": action_validity,
            "rows": group.copy()
        })

    if policy == "Cheapest-first":
        groups.sort(
            key=lambda g: (g["cost"], g["action"])
        )

        ordered = []

        for group in groups:
            rows = group["rows"].sort_values(
                by=["expected_cost", "q", "workflow_id"],
                ascending=[True, False, True],
                kind="stable"
            )
            ordered.extend(rows.to_dict("records"))

        return ordered

    if policy == "Best-model-first":
        groups.sort(
            key=lambda g: (-g["validity"], g["action"])
        )

        ordered = []

        for group in groups:
            rows = group["rows"].sort_values(
                by=["q", "expected_cost", "workflow_id"],
                ascending=[False, True, True],
                kind="stable"
            )
            ordered.extend(rows.to_dict("records"))

        return ordered

    if policy == "Random routing":
        if rng is None:
            raise ValueError("Random routing requires a random generator.")

        rng.shuffle(groups)

        ordered = []

        for group in groups:
            rows = group["rows"].to_dict("records")
            rng.shuffle(rows)
            ordered.extend(rows)

        return ordered

    raise ValueError(f"Unknown policy: {policy}")


# ============================================================
# 5. GET THE W00 FALLBACK FOR A TASK
# ============================================================

def get_w00(task_rows):
    fallback = task_rows[
        task_rows["workflow_id"] == "W00"
    ]

    if len(fallback) != 1:
        raise ValueError("Each task must have exactly one W00 row.")

    return fallback.iloc[0].to_dict()


# ============================================================
# 6. RUN ONE BASELINE EXPERIMENT
# ============================================================

def run_baseline(scenario, policy, repetition=None):

    scenario_id = scenario["scenario_id"]

    scenario_df = df[
        df["scenario_id"] == scenario_id
    ].copy()

    if scenario_df.empty:
        raise ValueError(f"No data for scenario {scenario_id}.")

    budget_limit = float(scenario["budget"])
    human_limit = float(scenario["human_capacity"])
    risk_limit = float(scenario["risk_limit"])
    scenario_deadline = float(scenario["deadline_minutes"])

    # Same task order for every policy and repetition
    ordered_tasks = sorted(tasks["task_id"].unique())

    task_deadlines = tasks.set_index(
        "task_id"
    )["deadline_minutes"].to_dict()

    # Reproducible random routing
    seed = None
    rng = None

    if policy == "Random routing":
        seed = RANDOM_SEED + repetition
        rng = random.Random(seed)

    total_reserved_cost = 0.0
    total_reserved_human = 0.0
    total_risk = 0.0

    selected_rows = []

    for task_id in ordered_tasks:

        task_rows = scenario_df[
            scenario_df["task_id"] == task_id
        ].copy()

        if task_rows.empty:
            raise ValueError(
                f"Missing data for {scenario_id}, {task_id}"
            )

        deadline = min(
            float(task_deadlines[task_id]),
            scenario_deadline
        )

        # Keep only eligible workflows that meet the deadline
        candidates = task_rows[
            (task_rows["eligible"] == 1)
            & (task_rows["max_time_minutes"] <= deadline)
        ].copy()

        fallback = get_w00(task_rows)

        ranked = rank_workflows(
            candidates, policy, rng
        )

        selected = None

        # Choose the first ranked workflow that fits
        # all remaining resource constraints.
        for option in ranked:

            fits_budget = (
                total_reserved_cost + option["max_cost"]
                <= budget_limit + 1e-9
            )

            fits_human = (
                total_reserved_human
                + option["max_human_minutes"]
                <= human_limit + 1e-9
            )

            fits_risk = (
                total_risk + option["r"]
                <= risk_limit + 1e-9
            )

            if fits_budget and fits_human and fits_risk:
                selected = option
                break

        # W00 is used only if no non-W00 option fits.
        if selected is None:
            selected = fallback

        total_reserved_cost += float(selected["max_cost"])
        total_reserved_human += float(
            selected["max_human_minutes"]
        )
        total_risk += float(selected["r"])

        selected_rows.append({
            **selected,
            "scenario_id": scenario_id,
            "policy": policy,
            "repetition": repetition,
            "random_seed": seed,
            "deadline_minutes": deadline
        })

    assignments = pd.DataFrame(selected_rows)

    # Calculate outcome and resource totals
    metrics = {
        "scenario_id": scenario_id,
        "policy": policy,
        "repetition": repetition,
        "random_seed": seed,
        "task_count": len(assignments),
        "expected_valid_completions": assignments["q"].sum(),
        "expected_invalid_releases": assignments["r"].sum(),
        "expected_safe_terminations": assignments["z"].sum(),
        "expected_cost": assignments["expected_cost"].sum(),
        "reserved_cost": assignments["max_cost"].sum(),
        "expected_human_minutes": assignments[
            "expected_human_minutes"
        ].sum(),
        "reserved_human_minutes": assignments[
            "max_human_minutes"
        ].sum(),
        "budget_limit": budget_limit,
        "human_capacity": human_limit,
        "risk_limit": risk_limit,
        "w00_count": (assignments["workflow_id"] == "W00").sum(),
        "w00_rate": (assignments["workflow_id"] == "W00").mean()
    }

    # Final feasibility checks
    if len(assignments) != len(ordered_tasks):
        raise AssertionError("Not exactly one assignment per task.")

    if assignments["task_id"].nunique() != len(ordered_tasks):
        raise AssertionError("Duplicate or missing task assignments.")

    if metrics["reserved_cost"] > budget_limit + 1e-7:
        raise AssertionError("Budget constraint violated.")

    if metrics["reserved_human_minutes"] > human_limit + 1e-7:
        raise AssertionError("Human capacity constraint violated.")

    if metrics["expected_invalid_releases"] > risk_limit + 1e-7:
        raise AssertionError("Risk constraint violated.")

    if not (
        assignments["max_time_minutes"]
        <= assignments["deadline_minutes"] + 1e-9
    ).all():
        raise AssertionError("Deadline constraint violated.")

    if not (
        assignments["eligible"] == 1
    ).all():
        raise AssertionError("An ineligible workflow was selected.")

    if not np.allclose(
        assignments["q"] + assignments["r"] + assignments["z"],
        1,
        atol=1e-9
    ):
        raise AssertionError("Outcome probabilities are inconsistent.")

    return assignments, metrics


# ============================================================
# 7. RUN ALL SCENARIOS AND POLICIES
# ============================================================

all_metrics = []

for scenario in scenarios:

    scenario_id = scenario["scenario_id"]

    print("\n======================================")
    print("SCENARIO:", scenario_id)
    print("======================================")

    for policy in POLICIES:

        repetitions = (
            range(1, RANDOM_REPETITIONS + 1)
            if policy == "Random routing"
            else [None]
        )

        for repetition in repetitions:

            assignments, metrics = run_baseline(
                scenario, policy, repetition
            )

            if repetition is None:
                run_name = policy.replace(" ", "_").lower()
            else:
                run_name = (
                    f"random_routing_rep_{repetition:02d}"
                )

            output_file = (
                RESULTS_DIR
                / f"assignments_{scenario_id}_{run_name}.csv"
            )

            assignments.to_csv(output_file, index=False)
            all_metrics.append(metrics)

            print(
                f"{policy:20s} "
                f"rep={str(repetition):>4s} | "
                f"quality={metrics['expected_valid_completions']:.4f} | "
                f"risk={metrics['expected_invalid_releases']:.4f} | "
                f"cost={metrics['expected_cost']:.4f} | "
                f"W00={metrics['w00_count']}"
            )


# ============================================================
# 8. SAVE RUN-LEVEL RESULTS
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

metrics_file = RESULTS_DIR / "baseline_all_runs.csv"
metrics_df.to_csv(metrics_file, index=False)


# ============================================================
# 9. SUMMARIZE RANDOM ROUTING
# ============================================================

random_df = metrics_df[
    metrics_df["policy"] == "Random routing"
]

random_metrics = [
    "expected_valid_completions",
    "expected_invalid_releases",
    "expected_safe_terminations",
    "expected_cost",
    "reserved_cost",
    "expected_human_minutes",
    "reserved_human_minutes",
    "w00_rate"
]

random_summary = (
    random_df.groupby("scenario_id")[random_metrics]
    .agg(["mean", "std"])
)

random_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in random_summary.columns
]

random_summary = random_summary.reset_index()

random_summary.to_csv(
    RESULTS_DIR / "random_routing_summary.csv",
    index=False
)


# ============================================================
# 10. SAVE COMPARISON TABLE
# ============================================================

deterministic_df = metrics_df[
    metrics_df["policy"] != "Random routing"
]

comparison_rows = []

for scenario_id in sorted(metrics_df["scenario_id"].unique()):

    scenario_deterministic = deterministic_df[
        deterministic_df["scenario_id"] == scenario_id
    ]

    for _, row in scenario_deterministic.iterrows():
        comparison_rows.append(row.to_dict())

    # Add mean and standard deviation for random routing
    random_row = random_summary[
        random_summary["scenario_id"] == scenario_id
    ].iloc[0]

    random_result = {
        "scenario_id": scenario_id,
        "policy": "Random routing (30-run mean)"
    }

    for metric in random_metrics:
        random_result[metric] = random_row[f"{metric}_mean"]
        random_result[f"{metric}_std"] = random_row[f"{metric}_std"]

    comparison_rows.append(random_result)

comparison_df = pd.DataFrame(comparison_rows)

comparison_file = RESULTS_DIR / "baseline_comparison.csv"
comparison_df.to_csv(comparison_file, index=False)


# ============================================================
# 11. FINISHED
# ============================================================

print("\n======================================")
print("BASELINE EXPERIMENTS COMPLETED")
print("======================================")

print("Total runs:", len(metrics_df))
print("Expected runs: 96")

print("\nResults saved in:", RESULTS_DIR)

print("\nGenerated files:")
print("- baseline_all_runs.csv")
print("- baseline_comparison.csv")
print("- random_routing_summary.csv")
print("- Individual assignment CSV files")

print("\nAll completed runs passed the feasibility checks.")

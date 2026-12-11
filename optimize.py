
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import pulp


# ============================================================
# 1. CONFIGURATION
# ============================================================

_parser = argparse.ArgumentParser(
    description="Optimize Human-AI QA workflow assignment for one scenario."
)
_parser.add_argument(
    "--scenario",
    default="Optimistic",
    help="Scenario ID from data/scenarios.json "
         "(Conservative, Base, or Optimistic; default: Optimistic).",
)
SCENARIO_ID = _parser.parse_args().scenario

TIME_LIMIT_SECONDS = 300
RELATIVE_GAP_TARGET = 0.0
TOLERANCE = 1e-6

EXPECTED_TASK_COUNT = 200
EXPECTED_WORKFLOW_COUNT = 42

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

TASK_FILE = DATA_DIR / "tasks.jsonl"
COEFFICIENT_FILE = DATA_DIR / "workflow_coefficients.csv"
SCENARIO_FILE = DATA_DIR / "scenarios.json"

RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. GENERAL HELPER FUNCTIONS
# ============================================================

def check(condition, message):
    """Stop execution if a validation condition fails."""
    if not condition:
        raise ValueError(f"VALIDATION FAILED: {message}")


def convert_eligible(series):
    """Convert eligible values into consistent 0/1 integers."""

    mapping = {
        "1": 1,
        "true": 1,
        "yes": 1,
        "0": 0,
        "false": 0,
        "no": 0
    }

    values = series.astype(str).str.strip().str.lower()
    converted = values.map(mapping)

    check(
        converted.notna().all(),
        "Invalid values found in eligible column."
    )

    return converted.astype(int)


def load_scenario():
    """Load the selected scenario from scenarios.json."""

    with open(SCENARIO_FILE, "r") as file:
        scenarios = json.load(file)

    matches = [
        scenario for scenario in scenarios
        if scenario["scenario_id"] == SCENARIO_ID
    ]

    check(
        len(matches) == 1,
        f"Scenario {SCENARIO_ID} not found or duplicated."
    )

    return matches[0]


def load_tasks():
    """Load and validate the task dataset."""

    tasks = pd.read_json(TASK_FILE, lines=True)

    required_columns = {
        "task_id",
        "deadline_minutes"
    }

    check(
        required_columns.issubset(tasks.columns),
        "Tasks dataset is missing required columns."
    )

    check(
        tasks["task_id"].notna().all(),
        "Missing task IDs."
    )

    tasks["task_id"] = (
        tasks["task_id"].astype(str).str.strip()
    )

    tasks["deadline_minutes"] = pd.to_numeric(
        tasks["deadline_minutes"],
        errors="coerce"
    )

    check(
        tasks["deadline_minutes"].notna().all(),
        "Invalid task deadlines."
    )

    check(
        tasks["task_id"].is_unique,
        "Duplicate task IDs found."
    )

    check(
        (tasks["deadline_minutes"] >= 0).all(),
        "Negative task deadlines found."
    )

    check(
        len(tasks) == EXPECTED_TASK_COUNT,
        f"Expected {EXPECTED_TASK_COUNT} tasks, found {len(tasks)}."
    )

    return tasks


def load_coefficients():
    """Load and validate workflow coefficients."""

    coefficients = pd.read_csv(COEFFICIENT_FILE)

    required_columns = {
        "scenario_id",
        "task_id",
        "workflow_id",
        "q",
        "r",
        "z",
        "expected_cost",
        "max_cost",
        "expected_human_minutes",
        "max_human_minutes",
        "max_time_minutes",
        "eligible"
    }

    check(
        required_columns.issubset(coefficients.columns),
        "Workflow coefficient file is missing required columns."
    )

    for column in ["scenario_id", "task_id", "workflow_id"]:
        check(
            coefficients[column].notna().all(),
            f"Missing values in {column}."
        )

        coefficients[column] = (
            coefficients[column].astype(str).str.strip()
        )

    numeric_columns = [
        "q",
        "r",
        "z",
        "expected_cost",
        "max_cost",
        "expected_human_minutes",
        "max_human_minutes",
        "max_time_minutes"
    ]

    for column in numeric_columns:
        coefficients[column] = pd.to_numeric(
            coefficients[column],
            errors="coerce"
        )

    check(
        coefficients[numeric_columns].notna().all().all(),
        "Missing or invalid numeric coefficient values."
    )

    coefficients["eligible"] = convert_eligible(
        coefficients["eligible"]
    )

    return coefficients


# ============================================================
# 3. VALIDATE THE SELECTED SCENARIO DATA
# ============================================================

def prepare_data(tasks, coefficients):

    scenario_data = coefficients[
        coefficients["scenario_id"] == SCENARIO_ID
    ].copy()

    check(
        len(scenario_data) == len(tasks) * EXPECTED_WORKFLOW_COUNT,
        "Unexpected coefficient row count for selected scenario."
    )

    check(
        not scenario_data.duplicated(
            ["task_id", "workflow_id"]
        ).any(),
        "Duplicate task-workflow combinations found."
    )

    check(
        set(scenario_data["task_id"]) == set(tasks["task_id"]),
        "Task IDs do not match between datasets."
    )

    expected_workflows = {
        f"W{i:02d}" for i in range(EXPECTED_WORKFLOW_COUNT)
    }

    check(
        set(scenario_data["workflow_id"]) == expected_workflows,
        "Unexpected workflow IDs found."
    )

    workflow_counts = (
        scenario_data.groupby("task_id")["workflow_id"].nunique()
    )

    check(
        (workflow_counts == EXPECTED_WORKFLOW_COUNT).all(),
        "Every task must have exactly 42 workflows."
    )

    # Check outcome probabilities.

    probability_sum = (
        scenario_data["q"]
        + scenario_data["r"]
        + scenario_data["z"]
    )

    check(
        ((probability_sum - 1).abs() <= TOLERANCE).all(),
        "q + r + z does not equal 1."
    )

    for column in ["q", "r", "z"]:
        check(
            (
                (scenario_data[column] >= -TOLERANCE)
                & (scenario_data[column] <= 1 + TOLERANCE)
            ).all(),
            f"Invalid probability values in {column}."
        )

    # Check resource values.

    resource_columns = [
        "expected_cost",
        "max_cost",
        "expected_human_minutes",
        "max_human_minutes",
        "max_time_minutes"
    ]

    check(
        (scenario_data[resource_columns] >= -TOLERANCE).all().all(),
        "Negative resource values found."
    )

    check(
        (
            scenario_data["expected_cost"]
            <= scenario_data["max_cost"] + TOLERANCE
        ).all(),
        "Expected cost exceeds maximum cost."
    )

    check(
        (
            scenario_data["expected_human_minutes"]
            <= scenario_data["max_human_minutes"] + TOLERANCE
        ).all(),
        "Expected human minutes exceed maximum human minutes."
    )

    # Check W00 safe termination.

    w00 = scenario_data[
        scenario_data["workflow_id"] == "W00"
    ]

    check(
        len(w00) == len(tasks),
        "W00 must exist exactly once for every task."
    )

    check(
        (w00["eligible"] == 1).all(),
        "W00 must be eligible for every task."
    )

    check(
        (w00["q"].abs() <= TOLERANCE).all(),
        "W00 must have q = 0."
    )

    check(
        (w00["r"].abs() <= TOLERANCE).all(),
        "W00 must have r = 0."
    )

    check(
        ((w00["z"] - 1).abs() <= TOLERANCE).all(),
        "W00 must have z = 1."
    )

    w00_zero_columns = [
        "expected_cost",
        "max_cost",
        "expected_human_minutes",
        "max_human_minutes",
        "max_time_minutes"
    ]

    for column in w00_zero_columns:
        check(
            (w00[column].abs() <= TOLERANCE).all(),
            f"W00 must have zero {column}."
        )

    print("\nDATA VALIDATION PASSED")
    print("Tasks:", len(tasks))
    print("Scenario coefficient rows:", len(scenario_data))
    print("Workflows per task:", EXPECTED_WORKFLOW_COUNT)
    print("W00 feasibility check passed.")

    # Attach each task's deadline to its workflow options.

    scenario_data = scenario_data.merge(
        tasks[["task_id", "deadline_minutes"]],
        on="task_id",
        how="left",
        validate="many_to_one"
    )

    # Keep only eligible workflows that meet task deadlines.

    options = scenario_data[
        (scenario_data["eligible"] == 1)
        &
        (
            scenario_data["max_time_minutes"]
            <= scenario_data["deadline_minutes"] + TOLERANCE
        )
    ].copy()

    option_counts = options.groupby("task_id").size()

    check(
        set(option_counts.index) == set(tasks["task_id"]),
        "At least one task has no eligible deadline-feasible workflow."
    )

    print("Eligible workflow construction completed.")
    print("Total eligible options:", len(options))

    return scenario_data, options


# ============================================================
# 4. PREPARE LOOKUP STRUCTURES
# ============================================================

def prepare_lookup(options, tasks):

    records = options.to_dict("records")

    option_by_key = {
        (row["task_id"], row["workflow_id"]): row
        for row in records
    }

    workflows_by_task = {}

    for task_id in tasks["task_id"]:
        workflows_by_task[task_id] = [
            workflow_id
            for (tid, workflow_id) in option_by_key
            if tid == task_id
        ]

    return records, option_by_key, workflows_by_task


# ============================================================
# 5. BUILD OPTIMIZATION MODEL
# ============================================================

def build_model(
    model_name,
    objective_column,
    objective_sense,
    tasks,
    records,
    workflows_by_task,
    option_by_key,
    budget,
    human_capacity,
    risk_limit,
    initial_pairs=None
):

    model = pulp.LpProblem(
        model_name,
        objective_sense
    )

    x = {}

    # Create binary decision variables.

    for row in records:

        task_id = row["task_id"]
        workflow_id = row["workflow_id"]

        key = (task_id, workflow_id)

        variable_name = f"x_{task_id}_{workflow_id}"

        x[key] = pulp.LpVariable(
            variable_name,
            cat="Binary"
        )

        # Warm start:
        # Primary model begins with W00 for every task.
        # Secondary model begins with the primary solution.

        if initial_pairs is None:
            initial_value = 1 if workflow_id == "W00" else 0
        else:
            initial_value = (
                1 if initial_pairs[task_id] == workflow_id else 0
            )

        x[key].setInitialValue(initial_value)

    # Exactly one workflow per task.

    for task_id in tasks["task_id"]:

        model += (
            pulp.lpSum(
                x[(task_id, workflow_id)]
                for workflow_id in workflows_by_task[task_id]
            ) == 1,
            f"Assignment_{task_id}"
        )

    # Reserved cost constraint.

    model += (
        pulp.lpSum(
            option_by_key[key]["max_cost"] * variable
            for key, variable in x.items()
        ) <= budget,
        "Reserved_Cost_Budget"
    )

    # Reserved human capacity constraint.

    model += (
        pulp.lpSum(
            option_by_key[key]["max_human_minutes"] * variable
            for key, variable in x.items()
        ) <= human_capacity,
        "Reserved_Human_Capacity"
    )

    # Expected invalid releases constraint.

    model += (
        pulp.lpSum(
            option_by_key[key]["r"] * variable
            for key, variable in x.items()
        ) <= risk_limit,
        "Expected_Invalid_Release_Limit"
    )

    # Objective.

    model += pulp.lpSum(
        option_by_key[key][objective_column] * variable
        for key, variable in x.items()
    )

    return model, x


# ============================================================
# 6. SOLVE MODEL AND SAVE CBC LOG
# ============================================================

def solve_model(model, stage_name):

    log_path = RESULTS_DIR / f"cbc_{stage_name}_{SCENARIO_ID}.log"

    solver = pulp.PULP_CBC_CMD(
        msg=False,
        timeLimit=TIME_LIMIT_SECONDS,
        gapRel=RELATIVE_GAP_TARGET,
        warmStart=True,
        logPath=str(log_path.resolve())
    )

    print(f"\nSolving {stage_name} optimization model...")
    print(f"Time limit: {TIME_LIMIT_SECONDS} seconds")
    print(f"CBC log: {log_path}")

    start_time = time.perf_counter()

    model.solve(solver)

    runtime = time.perf_counter() - start_time

    if log_path.exists():
        log_text = log_path.read_text(
            encoding="utf-8",
            errors="replace"
        )
    else:
        log_text = ""

    return runtime, log_path, log_text


# ============================================================
# 7. READ CBC BOUND AND TERMINATION MESSAGE
# ============================================================

FLOAT_PATTERN = (
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def last_number(pattern, text):

    matches = re.findall(
        pattern,
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if not matches:
        return None

    return float(matches[-1])


def parse_cbc_log(log_text, objective_sense):

    result_matches = re.findall(
        r"^Result\s*-\s*(.+?)\s*$",
        log_text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    cbc_result = result_matches[-1] if result_matches else "Unknown"

    # CBC's progress messages often contain a more precise
    # bound than the rounded final Upper/Lower bound line.
    #
    # For maximization, CBC may display a negative bound
    # because it internally transforms the objective.
    # Taking its absolute value restores the original bound.

    best_possible = last_number(
        rf"best possible\s+{FLOAT_PATTERN}",
        log_text
    )

    if best_possible is not None:
        best_bound = abs(best_possible)

    elif objective_sense == pulp.LpMaximize:

        best_bound = last_number(
            rf"Upper bound:\s*{FLOAT_PATTERN}",
            log_text
        )

    else:

        best_bound = last_number(
            rf"Lower bound:\s*{FLOAT_PATTERN}",
            log_text
        )

    return {
        "cbc_result": cbc_result,
        "best_bound": best_bound
    }


# ============================================================
# 8. DETERMINE THE TRUE SOLVER STATUS
# ============================================================

def classify_solver_status(model, cbc_result, has_feasible_solution):

    solution_status = getattr(model, "sol_status", None)

    optimal_code = pulp.constants.LpSolutionOptimal

    feasible_code = pulp.constants.LpSolutionIntegerFeasible

    result_lower = cbc_result.lower()

    # Explicitly prioritize a time-limit termination.
    # A feasible incumbent is not a proof of optimality.

    if "time limit" in result_lower or "stopped on time" in result_lower:

        if has_feasible_solution:
            return "FEASIBLE_NOT_PROVEN_OPTIMAL"

        return "NO_FEASIBLE_SOLUTION"

    # CBC explicitly reports an optimal solution.

    if "optimal solution found" in result_lower:
        return "OPTIMAL"

    # PuLP's solution status is more informative than
    # problem.status for distinguishing these cases.

    if solution_status == optimal_code:
        return "OPTIMAL"

    if solution_status == feasible_code:
        return "FEASIBLE_NOT_PROVEN_OPTIMAL"

    # A fully extracted and validated assignment is a
    # feasible solution even if the status field is unclear.

    if has_feasible_solution:
        return "FEASIBLE_NOT_PROVEN_OPTIMAL"

    return "NO_FEASIBLE_SOLUTION"


# ============================================================
# 9. CALCULATE RELATIVE OPTIMALITY GAP
# ============================================================

def calculate_gap(
    objective_sense,
    incumbent,
    best_bound,
    status
):

    if status == "OPTIMAL":
        return 0.0

    if incumbent is None or best_bound is None:
        return None

    denominator = abs(incumbent)

    if denominator < 1e-12:
        denominator = max(abs(best_bound), 1e-12)

    if objective_sense == pulp.LpMaximize:

        difference = best_bound - incumbent

    else:

        difference = incumbent - best_bound

    # A small negative difference can occur due to
    # numerical rounding.

    difference = max(0.0, difference)

    return difference / denominator


# ============================================================
# 10. EXTRACT SELECTED WORKFLOWS
# ============================================================

def extract_pairs(x, tasks, workflows_by_task):

    selected_pairs = {}

    for task_id in tasks["task_id"]:

        values = []

        for workflow_id in workflows_by_task[task_id]:

            value = x[(task_id, workflow_id)].varValue

            if value is None:
                return None

            if abs(value - round(value)) > 1e-5:
                return None

            values.append((workflow_id, value))

        selected = [
            workflow_id
            for workflow_id, value in values
            if value > 0.5
        ]

        if len(selected) != 1:
            return None

        selected_pairs[task_id] = selected[0]

    return selected_pairs


def make_selected_dataframe(selected_pairs, options):

    choices = pd.DataFrame(
        [
            {
                "task_id": task_id,
                "workflow_id": workflow_id
            }
            for task_id, workflow_id in selected_pairs.items()
        ]
    )

    selected = choices.merge(
        options,
        on=["task_id", "workflow_id"],
        how="left",
        validate="one_to_one"
    )

    return selected.sort_values("task_id").reset_index(drop=True)


# ============================================================
# 11. INDEPENDENTLY CHECK A SOLUTION BEFORE EXPORT
# ============================================================

def validate_candidate(
    selected,
    tasks,
    budget,
    human_capacity,
    risk_limit,
    quality_floor=None
):

    if len(selected) != len(tasks):
        return False

    if selected["task_id"].nunique() != len(tasks):
        return False

    if (selected["eligible"] != 1).any():
        return False

    if (
        selected["max_time_minutes"]
        > selected["deadline_minutes"] + TOLERANCE
    ).any():
        return False

    if (
        (
            selected["q"]
            + selected["r"]
            + selected["z"]
            - 1
        ).abs() > TOLERANCE
    ).any():
        return False

    if selected["max_cost"].sum() > budget + TOLERANCE:
        return False

    if (
        selected["max_human_minutes"].sum()
        > human_capacity + TOLERANCE
    ):
        return False

    if selected["r"].sum() > risk_limit + TOLERANCE:
        return False

    if quality_floor is not None:

        if selected["q"].sum() < quality_floor - TOLERANCE:
            return False

    return True


# ============================================================
# 12. PRINT SOLVER REPORT
# ============================================================

def print_solver_report(
    stage_name,
    model,
    runtime,
    log_info,
    corrected_status,
    incumbent,
    gap
):

    raw_problem_status = pulp.LpStatus.get(
        model.status,
        str(model.status)
    )

    raw_solution_status = pulp.constants.LpSolution.get(
        getattr(model, "sol_status", None),
        str(getattr(model, "sol_status", None))
    )

    print("\n-----------------------------------")
    print(f"{stage_name.upper()} SOLVER REPORT")
    print("-----------------------------------")

    print("CBC termination:", log_info["cbc_result"])
    print("PuLP problem.status:", raw_problem_status)
    print("PuLP sol_status:", raw_solution_status)

    print("Corrected solver classification:", corrected_status)

    print("Incumbent objective:", incumbent)
    print("Best bound:", log_info["best_bound"])

    if gap is None:
        print("Relative optimality gap: unavailable")
    else:
        print(f"Relative optimality gap: {gap * 100:.6f}%")

    print(f"Runtime: {runtime:.2f} seconds")

    print("-----------------------------------")


# ============================================================
# 13. LOAD INPUT DATA
# ============================================================

print("\n===================================")
print("HOTPOTQA WORKFLOW OPTIMIZATION")
print("===================================")

scenario = load_scenario()

BUDGET = float(scenario["budget"])
HUMAN_CAPACITY = float(scenario["human_capacity"])
RISK_LIMIT = float(scenario["risk_limit"])
EPSILON = float(scenario["epsilon"])

print("\nSelected scenario:", SCENARIO_ID)
print("Budget:", BUDGET)
print("Human capacity:", HUMAN_CAPACITY)
print("Risk limit:", RISK_LIMIT)
print("Deadline:", scenario["deadline_minutes"])
print("Primary preservation epsilon:", EPSILON)

tasks = load_tasks()

coefficients = load_coefficients()

scenario_data, options = prepare_data(
    tasks,
    coefficients
)

records, option_by_key, workflows_by_task = prepare_lookup(
    options,
    tasks
)

print("\nDATA LOADED")
print("Number of tasks:", len(tasks))
print("Number of coefficient rows:", len(scenario_data))
print("Number of eligible options:", len(options))

print("\nW00 initial solution prepared.")
print("Initial expected quality: 0")
print("Initial reserved cost: 0")
print("Initial reserved human minutes: 0")
print("Initial expected invalid releases: 0")


# ============================================================
# 14. PRIMARY OPTIMIZATION
# MAXIMIZE EXPECTED ANSWER QUALITY
# ============================================================

primary, x_primary = build_model(
    model_name="Primary_Quality_Maximization",
    objective_column="q",
    objective_sense=pulp.LpMaximize,
    tasks=tasks,
    records=records,
    workflows_by_task=workflows_by_task,
    option_by_key=option_by_key,
    budget=BUDGET,
    human_capacity=HUMAN_CAPACITY,
    risk_limit=RISK_LIMIT,
    initial_pairs=None
)

primary_runtime, primary_log_path, primary_log_text = solve_model(
    primary,
    "primary"
)

primary_log_info = parse_cbc_log(
    primary_log_text,
    pulp.LpMaximize
)

primary_pairs = extract_pairs(
    x_primary,
    tasks,
    workflows_by_task
)

if primary_pairs is None:
    raise RuntimeError(
        "Primary optimization did not produce a usable integer assignment. "
        "Check the primary CBC log."
    )

primary_selected = make_selected_dataframe(
    primary_pairs,
    options
)

check(
    validate_candidate(
        primary_selected,
        tasks,
        BUDGET,
        HUMAN_CAPACITY,
        RISK_LIMIT
    ),
    "Primary solution failed independent feasibility checks."
)

PRIMARY_QUALITY = float(primary_selected["q"].sum())

primary_status = classify_solver_status(
    primary,
    primary_log_info["cbc_result"],
    has_feasible_solution=True
)

primary_gap = calculate_gap(
    pulp.LpMaximize,
    PRIMARY_QUALITY,
    primary_log_info["best_bound"],
    primary_status
)

print_solver_report(
    "Primary",
    primary,
    primary_runtime,
    primary_log_info,
    primary_status,
    PRIMARY_QUALITY,
    primary_gap
)

print("Primary expected quality:", PRIMARY_QUALITY)


# ============================================================
# 15. SECONDARY OPTIMIZATION
# MINIMIZE EXPECTED COST
# ============================================================

# The secondary problem preserves the quality found by
# the primary model, within the specified epsilon.
#
# IMPORTANT:
# If the primary stage was not proven optimal, this is
# a cost minimization conditional on its best feasible
# quality, not on a proven global maximum.

QUALITY_FLOOR = PRIMARY_QUALITY - EPSILON

secondary, x_secondary = build_model(
    model_name="Secondary_Expected_Cost_Minimization",
    objective_column="expected_cost",
    objective_sense=pulp.LpMinimize,
    tasks=tasks,
    records=records,
    workflows_by_task=workflows_by_task,
    option_by_key=option_by_key,
    budget=BUDGET,
    human_capacity=HUMAN_CAPACITY,
    risk_limit=RISK_LIMIT,
    initial_pairs=primary_pairs
)

secondary += (
    pulp.lpSum(
        option_by_key[key]["q"] * variable
        for key, variable in x_secondary.items()
    ) >= QUALITY_FLOOR,
    "Preserve_Primary_Feasible_Quality"
)

secondary_runtime, secondary_log_path, secondary_log_text = solve_model(
    secondary,
    "secondary"
)

secondary_log_info = parse_cbc_log(
    secondary_log_text,
    pulp.LpMinimize
)

secondary_pairs = extract_pairs(
    x_secondary,
    tasks,
    workflows_by_task
)

secondary_selected = None

if secondary_pairs is not None:

    candidate = make_selected_dataframe(
        secondary_pairs,
        options
    )

    if validate_candidate(
        candidate,
        tasks,
        BUDGET,
        HUMAN_CAPACITY,
        RISK_LIMIT,
        quality_floor=QUALITY_FLOOR
    ):

        secondary_selected = candidate


secondary_has_feasible_solution = (
    secondary_selected is not None
)

secondary_status = classify_solver_status(
    secondary,
    secondary_log_info["cbc_result"],
    has_feasible_solution=secondary_has_feasible_solution
)

if secondary_has_feasible_solution:

    SECONDARY_COST = float(
        secondary_selected["expected_cost"].sum()
    )

else:

    SECONDARY_COST = None


secondary_gap = calculate_gap(
    pulp.LpMinimize,
    SECONDARY_COST,
    secondary_log_info["best_bound"],
    secondary_status
)

print_solver_report(
    "Secondary",
    secondary,
    secondary_runtime,
    secondary_log_info,
    secondary_status,
    SECONDARY_COST,
    secondary_gap
)


# ============================================================
# 16. CHOOSE FINAL ASSIGNMENT
# ============================================================

if secondary_has_feasible_solution:

    final_selected = secondary_selected
    final_assignment_stage = "secondary"

    print("\nUsing the secondary feasible solution.")

else:

    final_selected = primary_selected
    final_assignment_stage = "primary_fallback"

    print(
        "\nWARNING: No usable secondary assignment was obtained."
    )

    print("Using the primary feasible assignment instead.")


# ============================================================
# 17. CALCULATE FINAL SOLUTION RESULTS
# ============================================================

expected_quality = float(final_selected["q"].sum())

expected_cost = float(final_selected["expected_cost"].sum())

reserved_cost = float(final_selected["max_cost"].sum())

expected_invalid_releases = float(final_selected["r"].sum())

expected_valid_completions = float(final_selected["q"].sum())

expected_terminations = float(final_selected["z"].sum())

expected_human_minutes = float(
    final_selected["expected_human_minutes"].sum()
)

reserved_human_minutes = float(
    final_selected["max_human_minutes"].sum()
)


# ============================================================
# 18. FINAL FEASIBILITY CHECKS
# ============================================================

check(
    reserved_cost <= BUDGET + TOLERANCE,
    "Final reserved cost exceeds budget."
)

check(
    reserved_human_minutes <= HUMAN_CAPACITY + TOLERANCE,
    "Final reserved human minutes exceed capacity."
)

check(
    expected_invalid_releases <= RISK_LIMIT + TOLERANCE,
    "Final expected invalid releases exceed risk limit."
)

check(
    len(final_selected) == EXPECTED_TASK_COUNT,
    "Final assignment does not contain all tasks."
)


# ============================================================
# 19. EXPORT ASSIGNMENTS
# ============================================================

export_columns = [
    "scenario_id",
    "task_id",
    "workflow_id",
    "q",
    "r",
    "z",
    "expected_cost",
    "max_cost",
    "expected_human_minutes",
    "max_human_minutes",
    "max_time_minutes",
    "eligible",
    "deadline_minutes"
]

final_assignments = final_selected[export_columns].copy()

final_assignments = final_assignments.sort_values("task_id")

assignment_file = RESULTS_DIR / "assignments.csv"

scenario_assignment_file = (
    RESULTS_DIR / f"assignments_{SCENARIO_ID}.csv"
)

final_assignments.to_csv(
    assignment_file,
    index=False
)

final_assignments.to_csv(
    scenario_assignment_file,
    index=False
)


# ============================================================
# 20. EXPORT SUMMARY
# ============================================================

summary = {
    "scenario_id": SCENARIO_ID,

    "policy": "optimized",

    "final_assignment_stage": final_assignment_stage,

    "primary_status": primary_status,

    "primary_cbc_result": primary_log_info["cbc_result"],

    "primary_pulp_problem_status": pulp.LpStatus.get(
        primary.status,
        str(primary.status)
    ),

    "primary_pulp_solution_status": pulp.constants.LpSolution.get(
        getattr(primary, "sol_status", None),
        str(getattr(primary, "sol_status", None))
    ),

    "primary_objective": PRIMARY_QUALITY,

    "primary_best_bound": primary_log_info["best_bound"],

    "primary_relative_gap": primary_gap,

    "primary_gap_percent": (
        primary_gap * 100 if primary_gap is not None else None
    ),

    "primary_runtime_seconds": primary_runtime,

    "secondary_status": secondary_status,

    "secondary_cbc_result": secondary_log_info["cbc_result"],

    "secondary_pulp_problem_status": pulp.LpStatus.get(
        secondary.status,
        str(secondary.status)
    ),

    "secondary_pulp_solution_status": pulp.constants.LpSolution.get(
        getattr(secondary, "sol_status", None),
        str(getattr(secondary, "sol_status", None))
    ),

    "secondary_objective": SECONDARY_COST,

    "secondary_best_bound": secondary_log_info["best_bound"],

    "secondary_relative_gap": secondary_gap,

    "secondary_gap_percent": (
        secondary_gap * 100 if secondary_gap is not None else None
    ),

    "secondary_runtime_seconds": secondary_runtime,

    "expected_quality": expected_quality,

    "expected_cost": expected_cost,

    "reserved_cost": reserved_cost,

    "expected_invalid_releases": expected_invalid_releases,

    "expected_valid_completions": expected_valid_completions,

    "expected_terminations": expected_terminations,

    "expected_human_minutes": expected_human_minutes,

    "reserved_human_minutes": reserved_human_minutes,

    "budget": BUDGET,

    "human_capacity": HUMAN_CAPACITY,

    "risk_limit": RISK_LIMIT,

    "quality_preservation_floor": QUALITY_FLOOR,

    "primary_log_file": str(primary_log_path),

    "secondary_log_file": str(secondary_log_path),

    "optimality_note": (
        "Only a status of OPTIMAL indicates that CBC proved optimality. "
        "FEASIBLE_NOT_PROVEN_OPTIMAL indicates a feasible incumbent "
        "without a proof of global optimality."
    )
}


summary_file = RESULTS_DIR / "summary.json"

scenario_summary_file = (
    RESULTS_DIR / f"summary_{SCENARIO_ID}.json"
)

with open(summary_file, "w") as file:
    json.dump(summary, file, indent=4)

with open(scenario_summary_file, "w") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# 21. DISPLAY FINAL RESULTS
# ============================================================

print("\n===================================")
print("OPTIMIZATION COMPLETED")
print("===================================")

print("Scenario:", SCENARIO_ID)

print("\nPRIMARY OPTIMIZATION")
print("Status:", primary_status)
print("Expected quality:", round(PRIMARY_QUALITY, 6))
print("Best bound:", primary_log_info["best_bound"])

if primary_gap is not None:
    print(f"Optimality gap: {primary_gap * 100:.6f}%")

print("\nSECONDARY OPTIMIZATION")
print("Status:", secondary_status)
print("Expected cost:", SECONDARY_COST)
print("Best bound:", secondary_log_info["best_bound"])

if secondary_gap is not None:
    print(f"Optimality gap: {secondary_gap * 100:.6f}%")

print("\nFINAL ASSIGNMENT")
print("Assignment stage:", final_assignment_stage)
print("Expected quality:", round(expected_quality, 6))
print("Expected cost:", round(expected_cost, 6))
print("Reserved cost:", round(reserved_cost, 6))
print("Expected invalid releases:", round(expected_invalid_releases, 6))
print("Expected valid completions:", round(expected_valid_completions, 6))
print("Expected terminations:", round(expected_terminations, 6))
print("Expected human minutes:", round(expected_human_minutes, 6))
print("Reserved human minutes:", round(reserved_human_minutes, 6))

print("\nFILES SAVED")
print(assignment_file)
print(scenario_assignment_file)
print(summary_file)
print(scenario_summary_file)
print(primary_log_path)
print(secondary_log_path)

print("\n===================================")
print("OPTIMIZATION FINISHED")
print("===================================")

if primary_status == "OPTIMAL":
    print("Primary stage: global optimum proven.")
else:
    print("Primary stage: feasible solution; global optimum not proven.")

if secondary_status == "OPTIMAL":
    print("Secondary stage: minimum expected cost proven.")
else:
    print("Secondary stage: feasible solution; minimum cost not proven.")

print("\nRemember: A feasible solution is not automatically an optimal solution.")



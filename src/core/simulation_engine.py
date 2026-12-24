"""Monte Carlo execution feasibility simulation for structured sample plans."""

import random
from typing import Any

from src.schemas.execution_model import ExecutionAssumption


def count_prescribed_sets(plan: dict[str, Any]) -> int:
    total = 0
    for week in plan.get("weeks", []):
        for session in week.get("sessions", []):
            for exercise in session.get("exercises", []):
                sets = int(exercise.get("sets", 0))
                if sets < 0:
                    raise ValueError("sets cannot be negative")
                total += sets
    if total == 0:
        raise ValueError("Plan must contain at least one prescribed set")
    return total


def simulate_plan(
    plan: dict[str, Any],
    trials: int = 10_000,
    assumption: ExecutionAssumption | None = None,
    seed: int | None = 42,
) -> dict[str, float | int]:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    assumption = assumption or ExecutionAssumption()
    total_sets = count_prescribed_sets(plan)
    p = assumption.set_completion_probability
    rng = random.Random(seed)
    completed_counts = [
        sum(rng.random() < p for _ in range(total_sets)) for _ in range(trials)
    ]
    target_sets = int(__import__("math").ceil(0.70 * total_sets))
    target_count = sum(count >= target_sets for count in completed_counts)
    return {
        "prescribed_sets": total_sets,
        "trials": trials,
        "assumed_set_completion_probability": p,
        "expected_set_completion_rate": sum(completed_counts) / (trials * total_sets),
        "completion_target_sets": target_sets,
        "probability_meeting_set_completion_target": target_count / trials,
        "probability_full_plan_completion": sum(
            count == total_sets for count in completed_counts
        )
        / trials,
    }

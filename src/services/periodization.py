from __future__ import annotations

import math
from typing import Any
from datetime import date, timedelta

def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def calculate_load(
    starting_load: float | None,
    unit: str = "kg",
    intensity_percent: float | None = None,
) -> float | None:
    """
    Calculate a target load from an explicitly supplied working load.

    intensity_percent is an optional percentage of that working load,
    not a percentage of 1RM. Do not pass dataset intensity here.
    """
    if starting_load is None or starting_load <= 0:
        return None

    if intensity_percent is None:
        return round(starting_load, 2)

    fraction = clamp(intensity_percent, 50, 100) / 100
    return round(starting_load * fraction, 2)


def choose_action(
    completed_all_sets: bool,
    completed_target_reps: bool,
    effort: int,
    fatigue: int,
) -> tuple[str, str]:
    """Return a transparent demonstration progression decision."""
    if fatigue >= 9:
        return "deload", "Very high reported fatigue; reduce training demand."

    if not completed_all_sets:
        return "reduce", "Not all prescribed sets were completed."

    if not completed_target_reps:
        return "maintain", "The target repetitions were not completed."

    if effort >= 9:
        return "maintain", "Very high effort; do not increase the load."

    if fatigue >= 7:
        return "maintain", "Elevated fatigue; hold the current load."

    return "progress", "Targets were completed at manageable effort."


def make_week_schedule(
    weeks: int,
    fatigue: int = 1,
    performance_declining: bool = False,
) -> list[dict[str, Any]]:
    """
    Create a simple, explainable phase schedule.

    A planned recovery week is scheduled at week 4 when the plan is long
    enough. The final week is not automatically a deload if it is already
    a recovery week or the plan ends earlier.
    """
    schedule: list[dict[str, Any]] = []

    for week in range(1, weeks + 1):
        planned_deload = week % 4 == 0 and week < weeks

        condition_deload = (
            fatigue >= 9
            or (fatigue >= 8 and performance_declining)
        )

        is_deload = planned_deload or condition_deload

        if is_deload:
            phase = "Deload / recovery"
            reason = (
                "Recovery week scheduled by the periodization plan."
                if planned_deload
                else "Fatigue and performance indicators suggest reducing demand."
            )
        elif week <= min(3, weeks):
            phase = "Accumulation"
            reason = "Build training consistency and productive volume."
        elif week == weeks:
            phase = "Realization / consolidation"
            reason = "Consolidate progress without forcing maximal attempts."
        else:
            phase = "Intensification"
            reason = "Prioritize quality work and gradual progression."

        schedule.append({
            "week": week,
            "phase": phase,
            "is_deload": is_deload,
            "phase_note": reason,
            "set_multiplier": 0.6 if is_deload else 1.0,
        })

    return schedule


def make_powerlifting_schedule(
    weeks: int,
    competition_date: date,
    fatigue: int = 1,
    performance_declining: bool = False,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """
    Create an initial powerlifting competition-preparation schedule.

    Phases are determined by the number of days remaining
    until the competition.

    This is a prototype scheduling heuristic, not a validated
    individualized strength-training prescription.
    """

    if weeks < 4 or weeks > 12:
        raise ValueError(
            "Powerlifting preparation must be between 4 and 12 weeks."
        )

    today = today or date.today()

    days_until_competition = (
        competition_date - today
    ).days

    if days_until_competition < 7:
        raise ValueError(
            "At least 7 days must remain before the competition."
        )

    if days_until_competition > weeks * 7:
        raise ValueError(
            "Competition date falls outside the selected preparation period."
        )

    schedule = []

    for week in range(1, weeks + 1):

        week_start = today + timedelta(
            days=(week - 1) * 7
        )

        week_end = week_start + timedelta(days=6)

        days_remaining = (
            competition_date - week_start
        ).days

        competition_week = (
            week_start <= competition_date <= week_end
        )

        # Determine the competition preparation phase.
        if days_remaining <= 7:
            phase = "Competition taper"
            phase_note = (
                "Reduce training volume and allow recovery "
                "before the competition."
            )
            set_multiplier = 0.5

        elif days_remaining <= 21:
            phase = "Realization"
            phase_note = (
                "Emphasize competition-specific squat, "
                "bench press and deadlift practice."
            )
            set_multiplier = 0.8

        elif days_remaining <= 42:
            phase = "Intensification"
            phase_note = (
                "Emphasize progressive competition-lift "
                "specificity while managing training volume."
            )
            set_multiplier = 0.9

        else:
            phase = "Accumulation"
            phase_note = (
                "Develop foundational strength and "
                "productive training volume."
            )
            set_multiplier = 1.0

        # Apply an existing fatigue warning without
        # overriding the competition taper.
        fatigue_warning = (
            fatigue >= 9
            or (fatigue >= 8 and performance_declining)
        )

        if fatigue_warning and phase != "Competition taper":
            phase_note += (
                " Elevated fatigue or declining performance "
                "has been reported; review training demand."
            )

        is_deload = phase == "Competition taper"

        schedule.append({
            "week": week,
            "week_start": week_start.isoformat(),
            "week_end": week_end.isoformat(),
            "phase": phase,
            "is_deload": is_deload,
            "phase_note": phase_note,
            "set_multiplier": set_multiplier,
            "competition_week": competition_week,
            "days_until_competition_at_week_start": days_remaining,
            "mandatory_competition_lifts": [
                "Squat (Barbell)",
                "Bench Press (Barbell)",
                "Deadlift (Barbell)",
            ],
        })

    return schedule


def make_competition_schedule(
    weeks: int,
    competition_date: date,
    fatigue: int = 1,
    performance_declining: bool = False,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """
    Build a transparent, calendar-aware competition schedule.

    This is a demonstration heuristic, not a validated prescription.
    The schedule does not establish that a performance target is achievable.
    """
    if weeks < 1:
        raise ValueError("weeks must be at least 1.")

    today = today or date.today()
    days_until_competition = (competition_date - today).days

    if days_until_competition < 0:
        raise ValueError("competition_date is in the past.")

    schedule: list[dict[str, Any]] = []

    for week in range(1, weeks + 1):
        week_start = today + timedelta(days=(week - 1) * 7)
        week_end = week_start + timedelta(days=6)

        days_at_week_start = (competition_date - week_start).days
        days_at_week_end = (competition_date - week_end).days

        # The competition date falls within this scheduled week.
        competition_week = (
            week_start <= competition_date <= week_end
        )

        # A taper is only scheduled when the competition is approaching.
        taper_window = (
            0 <= days_at_week_start <= 7
            or competition_week
        )

        condition_deload = (
            fatigue >= 9
            or (fatigue >= 8 and performance_declining)
        )

        if week_start > competition_date:
            phase = "Post-competition / review"
            reason = (
                "This scheduled week begins after the competition date."
            )
            is_deload = False

        elif taper_window:
            phase = "Competition taper"
            reason = (
                "Reduce planned training demand as the competition approaches. "
                "This is a scheduling heuristic, not an individualized "
                "or clinically validated taper prescription."
            )
            is_deload = True

        elif condition_deload and week == 1:
            phase = "Deload / recovery"
            reason = (
                "Current fatigue and performance indicators trigger "
                "a recovery adjustment for the first scheduled week."
            )
            is_deload = True

        elif week % 4 == 0 and days_at_week_end > 7:
            phase = "Deload / recovery"
            reason = "Scheduled recovery week in the demonstration plan."
            is_deload = True

        elif days_at_week_start > 14:
            phase = (
                "Accumulation"
                if week <= min(3, weeks)
                else "Intensification"
            )
            reason = (
                "Build training consistency and productive volume."
                if phase == "Accumulation"
                else "Prioritize quality work and gradual progression."
            )
            is_deload = False

        else:
            phase = "Realization / consolidation"
            reason = (
                "Consolidate training progress before the competition."
            )
            is_deload = False

        schedule.append({
            "week": week,
            "week_start": week_start.isoformat(),
            "week_end": week_end.isoformat(),
            "phase": phase,
            "is_deload": is_deload,
            "phase_note": reason,
            "set_multiplier": 0.6 if is_deload else 1.0,
            "days_until_competition_at_week_start": days_at_week_start,
            "days_until_competition_at_week_end": days_at_week_end,
            "competition_week": competition_week,
        })

    return schedule


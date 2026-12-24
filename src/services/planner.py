from __future__ import annotations

import math
from datetime import date
from typing import Any

import pandas as pd
from fastapi import HTTPException

from src.ml.dataset import (
    candidate_rows,
    load_dataset,
    load_ml_bundle,
    normalize,
    predict_prescription,
    summarize_exercises,
)
from src.schemas.athlete_input import AthleteInput
from src.services.periodization import (
    choose_action,
    make_competition_schedule,
    make_week_schedule,
)
from src.services.state_store import load_program_state


def make_plan( athlete: AthleteInput, user_id: str,
) -> dict[str, Any]:
    try:
        df = load_dataset()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Load the athlete's saved programme state.
    state = load_program_state(user_id)

    # Reset programme-week tracking if the requested programme duration changes.
    if state.get("weeks") != athlete.weeks:
        state["weeks"] = athlete.weeks
        state["current_week"] = 1
        state["completed_weeks"] = []

    saved_week = int(state.get("current_week", 1))
    week_no = athlete.week_number if athlete.week_number is not None else saved_week

    if week_no > athlete.weeks:
        raise HTTPException(
            status_code=422,
            detail=f"Week {week_no} exceeds the {athlete.weeks}-week programme.",
        )

    # Restore saved loads, then apply any manual starting-load overrides.
    current_loads = {
        normalize(name): float(load)
        for name, load in state.get("current_loads_kg", {}).items()
        if load is not None and math.isfinite(float(load)) and float(load) > 0
    }

    for name, load in athlete.starting_loads_kg.items():
        if load is not None and math.isfinite(float(load)) and float(load) > 0:
            current_loads[normalize(name)] = float(load)

    state["current_loads_kg"] = current_loads

    catalogue = summarize_exercises(candidate_rows(df, athlete))

    if catalogue.empty:
        catalogue = summarize_exercises(df)
        selection_note = (
            "The requested metadata filters returned no usable records. "
            "The overall dataset catalogue was used instead."
        )
    else:
        selection_note = (
            "Exercise candidates were filtered using available program metadata."
        )

    if catalogue.empty:
        raise HTTPException(
            status_code=422,
            detail="No usable exercises found in the program dataset.",
        )

    # For competition-focused plans, place the target exercise first
    # in the eligible catalogue so the existing day assignment prioritizes it.
    if athlete.competition_date is not None:
        target_key = normalize(athlete.target_exercise or "")

        target_matches = catalogue["exercise_name"].map(normalize).eq(target_key)

        if not target_key or not target_matches.any():
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Target exercise '{athlete.target_exercise}' was not "
                    "found in the eligible exercise catalogue. Use the "
                    "exact exercise name shown by the dataset and check "
                    "your exclusions and equipment filters."
                ),
            )

        target_rows = catalogue.loc[target_matches]
        other_rows = catalogue.loc[~target_matches]

        catalogue = pd.concat(
            [target_rows, other_rows],
            ignore_index=True,
        )

    catalogue = catalogue.reset_index(drop=True)

    excluded = {normalize(name) for name in athlete.excluded_exercises}

    if excluded:
        catalogue = catalogue[
            ~catalogue["exercise_name"].map(normalize).isin(excluded)
        ].reset_index(drop=True)

    if catalogue.empty:
        raise HTTPException(
            status_code=422,
            detail="All available exercises were excluded. Change the exclusions.",
        )

    # Keep the existing demo action visible, but do not use it to
    # automatically increase loads just because a plan was generated.
    simulated_action, simulated_reason = choose_action(
        completed_all_sets=athlete.simulation_completed_all_sets,
        completed_target_reps=athlete.simulation_completed_target_reps,
        effort=athlete.simulation_effort,
        fatigue=athlete.fatigue,
    )

    if athlete.competition_date is not None:
        if athlete.competition_date < date.today():
            raise HTTPException(
                status_code=422,
                detail=(
                    "The competition date is in the past. "
                    "Provide a future date to generate a new "
                    "competition preparation plan."
                ),
            )

        schedule = make_competition_schedule(
            weeks=athlete.weeks,
            competition_date=athlete.competition_date,
            fatigue=athlete.fatigue,
            performance_declining=athlete.performance_declining,
        )
    else:
        schedule = make_week_schedule(
            weeks=athlete.weeks,
            fatigue=athlete.fatigue,
            performance_declining=athlete.performance_declining,
        )

    week_info = schedule[week_no - 1]
    is_deload = week_info["is_deload"]
    set_multiplier = week_info["set_multiplier"]

    sessions = []

    for day_no in range(1, athlete.days_per_week + 1):
        day_catalogue = catalogue.iloc[(day_no - 1) :: athlete.days_per_week].head(
            athlete.exercises_per_session
        )

        exercises = []

        for item in day_catalogue.to_dict(orient="records"):
            exercise_name = item["exercise_name"]
            exercise_key = normalize(exercise_name)

            # Try to obtain the initial prescription from the Random Forest.
            ml_prediction = predict_prescription(
                athlete=athlete,
                exercise=item,
                week_no=week_no,
                day_no=day_no,
            )

            # If the model is unavailable, retain dataset-derived prescriptions.
            if ml_prediction is not None:
                predicted_sets = ml_prediction["sets"]
                predicted_reps = ml_prediction["reps"]
            else:
                predicted_sets = int(item["sets"])
                predicted_reps = item["reps"]

            # Workout feedback is history only in this version. Every newly
            # generated plan uses the model prediction or dataset fallback.
            base_sets = predicted_sets
            base_reps = predicted_reps
            base_duration_seconds = item.get("duration_seconds")

            final_sets = max(
                1,
                int(math.floor(base_sets * set_multiplier)),
            )

            last_action = "not_applicable_feedback_is_history_only"

            entry = {
                "exercise_name": exercise_name,
                "sets": final_sets,
                "prescription_type": item["prescription_type"],
                "dataset_intensity_0_10": item["dataset_intensity_0_10"],
                "prescription_source": (
                    "random_forest_plus_rule_based_periodization"
                    if ml_prediction is not None
                    else "dataset_median_plus_rule_based_periodization"
                ),
                "phase": week_info["phase"],
                "is_deload": is_deload,
                "progression_action": (
                    "maintain_during_deload"
                    if is_deload
                    else "no_automatic_load_progression"
                ),
                "last_recorded_action": last_action,
                "progression_reason": (
                    "Deload week: avoid load increases."
                    if is_deload
                    else "Workout feedback is stored as history only and does not change prescriptions."
                ),
            }

            if item["prescription_type"] == "time":
                if base_duration_seconds is None:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            f"No duration prescription is available for "
                            f"{exercise_name}."
                        ),
                    )

                entry["duration_seconds"] = int(base_duration_seconds)
            else:
                entry["reps"] = int(base_reps)

            current_load = current_loads.get(exercise_key)

            if current_load is not None:
                entry["load_kg"] = round(current_load, 2)
                entry["load_source"] = "saved_or_athlete_supplied_working_load"
                entry["next_exposure_load_kg"] = round(current_load, 2)
                entry["load_progression_status"] = "manual_starting_load"
            else:
                entry["load_kg"] = None
                entry["load_source"] = "not_provided"
                entry["next_exposure_load_kg"] = None
                entry["load_progression_status"] = "starting_load_required"

            exercises.append(entry)

        sessions.append(
            {
                "day": day_no,
                "exercises": exercises,
            }
        )

    # Plan generation is intentionally read-only. The schedule and its
    # feedback-validation prescriptions are persisted only after the user
    # explicitly accepts it through POST /accept-plan.

    response = {
        "athlete_id": user_id,
        "athlete": athlete.model_dump(),
        "programme": {
            "total_weeks": athlete.weeks,
            "requested_week": week_no,
            "saved_current_week": state["current_week"],
            "completed_weeks": state["completed_weeks"],
            "week_completed": week_no in state["completed_weeks"],
            "advance_requires_completion_confirmation": True,
        },
        "engine_type": (
            "Random Forest prescription prediction with rule-based periodization"
        ),
        "ml_model_loaded": load_ml_bundle() is not None,
        "dataset_rows_after_exact_deduplication": int(len(df)),
        "candidate_exercise_count": int(len(catalogue)),
        "selection_note": selection_note,
        "simulated_condition": {
            "fatigue": athlete.fatigue,
            "performance_declining": athlete.performance_declining,
            "completed_all_sets": athlete.simulation_completed_all_sets,
            "completed_target_reps": athlete.simulation_completed_target_reps,
            "effort": athlete.simulation_effort,
            "demo_recommended_action": simulated_action,
            "demo_reason": simulated_reason,
            "note": (
                "These simulation inputs are for demonstration only. "
                "They do not confirm that the workout was actually completed."
            ),
        },
        "restrictions": {
            "excluded_exercises": athlete.excluded_exercises,
            "notes": athlete.restriction_notes,
            "warning": (
                "Exercise exclusions are user-selected demo filters, not "
                "medical clearance or a determination that other exercises "
                "are safe for an injury."
            ),
        },
        "limitations": [
            "Research/demo prototype, not clinically validated.",
            "Dataset intensity remains on its original 0-10 scale; it is not assumed to be RPE or a percentage of 1RM.",
            "The Random Forest predicts initial sets and repetitions when its prediction is available. Dataset-derived prescriptions are used as a fallback.",
            "Workout feedback is stored as history only and does not change prescriptions or working loads.",
            "The generated schedule is not saved until the user accepts it through POST /accept-plan.",
            "Exercises without a supplied or saved working load retain a null load.",
            "Exercise selection does not yet optimize muscle-group balance.",
        ],
        "weeks": [
            {
                "week": week_no,
                "phase": week_info["phase"],
                "is_deload": is_deload,
                "phase_note": week_info["phase_note"],
                **(
                    {
                        "week_start": week_info["week_start"],
                        "week_end": week_info["week_end"],
                        "days_until_competition_at_week_start": (
                            week_info["days_until_competition_at_week_start"]
                        ),
                        "days_until_competition_at_week_end": (
                            week_info["days_until_competition_at_week_end"]
                        ),
                        "competition_week": week_info["competition_week"],
                    }
                    if athlete.competition_date is not None
                    else {}
                ),
                "sessions": sessions,
            }
        ],
    }

    # Add competition-day information only for competition-focused plans.
    # This is separate from the training-week schedule.
    if athlete.competition_date is not None:
        response["competition"] = {
            "date": athlete.competition_date.isoformat(),
            "target_exercise": athlete.target_exercise,
            "target_metric": athlete.target_metric,
            "current_performance": athlete.current_performance,
            "target_performance": athlete.target_performance,
            "target_load": athlete.target_load,
            "target_load_unit": athlete.target_load_unit,
            "performance_unit": athlete.performance_unit,
            "status": "scheduled",
            "assessment": {
                "mode": "simulated",
                "estimated_1rm": None,
                "rpe": None,
                "actual_result": None,
                "status": "not_assessed",
            },
            "note": (
                "Competition-day assessment is a demo placeholder. "
                "No actual Lift Analyzer measurements or competition "
                "results have been received."
            ),
        }

    return response

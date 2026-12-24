"""Workout history and week completion. Feedback never changes prescriptions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from src.core.database import get_collection
from src.ml.dataset import normalize
from src.schemas.complete_week_request import CompleteWeekRequest
from src.schemas.workout_feedback import WorkoutFeedback
from src.services.state_store import load_program_state, save_program_state

FEEDBACK_COLLECTION = "workout_feedback"


def record_workout_feedback(feedback: WorkoutFeedback) -> dict[str, Any]:
    state = load_program_state(feedback.athlete_id)
    if not state.get("active_program_id"):
        raise HTTPException(
            status_code=409,
            detail="Accept a programme before recording workout feedback.",
        )

    week_number = feedback.week_number
    current_week = int(state.get("current_week", 1))
    if week_number != current_week:
        raise HTTPException(
            status_code=409,
            detail=f"The athlete's current week is {current_week}. Feedback for Week {week_number} cannot be recorded.",
        )

    planned = state.get("planned_exercises_by_week", {}).get(str(week_number), [])
    prescriptions = state.get("prescriptions_by_week", {}).get(str(week_number), {})
    exercise_key = normalize(feedback.exercise_name)
    saved = prescriptions.get(exercise_key)
    if exercise_key not in planned or saved is None:
        raise HTTPException(
            status_code=422,
            detail=f"{feedback.exercise_name} is not in the accepted plan for Week {week_number}.",
        )

    saved_sets = int(saved["sets"])
    if feedback.planned_sets != saved_sets:
        raise HTTPException(
            status_code=422,
            detail=f"The accepted plan specifies {saved_sets} sets, not {feedback.planned_sets}.",
        )

    prescription_type = saved.get("prescription_type")
    if prescription_type == "time":
        duration = saved.get("duration_seconds")
        if (
            duration is None
            or feedback.planned_reps is not None
            or feedback.planned_duration_seconds != int(duration)
        ):
            raise HTTPException(
                status_code=422,
                detail="The submitted duration target does not match the accepted plan.",
            )
        if (
            feedback.average_completed_duration_seconds is None
            or feedback.average_completed_reps is not None
        ):
            raise HTTPException(
                status_code=422,
                detail="Provide completed duration only for a time-based exercise.",
            )
        target_achieved = feedback.average_completed_duration_seconds >= duration
    elif prescription_type == "reps":
        reps = saved.get("reps")
        if (
            reps is None
            or feedback.planned_duration_seconds is not None
            or feedback.planned_reps != int(reps)
        ):
            raise HTTPException(
                status_code=422,
                detail="The submitted rep target does not match the accepted plan.",
            )
        if (
            feedback.average_completed_reps is None
            or feedback.average_completed_duration_seconds is not None
        ):
            raise HTTPException(
                status_code=422,
                detail="Provide completed reps only for a rep-based exercise.",
            )
        target_achieved = feedback.average_completed_reps >= reps
    else:
        raise HTTPException(
            status_code=409,
            detail="The accepted plan has an unsupported prescription type.",
        )

    if feedback.completed_sets > saved_sets:
        raise HTTPException(
            status_code=422, detail="Completed sets cannot exceed planned sets."
        )

    if feedback.completed_sets < saved_sets:
        action, reason = "incomplete", "Not all planned sets were completed."
    elif not target_achieved:
        action, reason = (
            "target_not_met",
            "The planned repetition or duration target was not achieved.",
        )
    elif feedback.effort >= 9:
        action, reason = "high_effort", "The reported effort was very high."
    else:
        action, reason = "completed", "The planned work was completed."

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **feedback.model_dump(),
        "athlete_key": normalize(feedback.athlete_id),
        "exercise_key": exercise_key,
        "program_id": state["active_program_id"],
        "recommended_action": action,
        "reason": reason,
    }
    collection = get_collection(FEEDBACK_COLLECTION)
    if collection.find_one(
        {
            "athlete_key": record["athlete_key"],
            "exercise_key": exercise_key,
            "week_number": week_number,
            "program_id": state["active_program_id"],
        }
    ):
        raise HTTPException(
            status_code=409,
            detail=f"Feedback for {feedback.exercise_name} has already been recorded for Week {week_number}.",
        )
    collection.insert_one(record)

    return {
        "athlete_id": feedback.athlete_id,
        "exercise_name": feedback.exercise_name,
        "week_number": week_number,
        "recommended_action": action,
        "reason": reason,
        "feedback_saved": True,
        "plan_changed": False,
        "adaptive_state_saved": False,
        "message": "Workout feedback was saved to history only. It does not change future prescriptions or working loads.",
    }


def get_training_history(athlete_id: str, limit: int = 100) -> dict[str, Any]:
    safe_limit = max(1, min(int(limit), 500))
    records = list(
        get_collection(FEEDBACK_COLLECTION)
        .find(
            {"athlete_key": normalize(athlete_id)},
            {"_id": 0, "athlete_key": 0, "exercise_key": 0},
        )
        .sort("timestamp", -1)
        .limit(safe_limit)
    )
    return {"athlete_id": athlete_id, "count": len(records), "records": records}


def complete_week(request: CompleteWeekRequest) -> dict[str, Any]:
    state = load_program_state(request.athlete_id)
    if not state.get("active_program_id") or state.get("weeks") is None:
        raise HTTPException(
            status_code=409, detail="Accept a programme before completing a week."
        )

    week_number = request.week_number
    current_week = int(state.get("current_week", 1))
    if week_number != current_week:
        raise HTTPException(
            status_code=409,
            detail=f"The saved current week is {current_week}. Cannot complete Week {week_number}.",
        )
    if week_number in state.get("completed_weeks", []) or week_number in state.get(
        "incomplete_weeks", []
    ):
        raise HTTPException(
            status_code=409, detail=f"Week {week_number} has already been closed."
        )

    planned = set(state.get("planned_exercises_by_week", {}).get(str(week_number), []))
    if not planned:
        raise HTTPException(
            status_code=409,
            detail="No exercises are saved for this week of the accepted programme.",
        )

    records = list(
        get_collection(FEEDBACK_COLLECTION).find(
            {
                "athlete_key": normalize(request.athlete_id),
                "program_id": state["active_program_id"],
                "week_number": week_number,
            },
            {"_id": 0, "exercise_key": 1},
        )
    )
    recorded = {item.get("exercise_key") for item in records}
    missing = sorted(planned - recorded)
    if missing and not request.close_as_incomplete:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Record feedback for every planned exercise, or explicitly close the week as incomplete.",
                "athlete_id": request.athlete_id,
                "week_number": week_number,
                "missing_feedback_count": len(missing),
                "missing_exercises": missing,
            },
        )

    if request.close_as_incomplete:
        state["incomplete_weeks"] = sorted(
            set(state.get("incomplete_weeks", []) + [week_number])
        )
        status = "closed_incomplete"
    else:
        state["completed_weeks"] = sorted(
            set(state.get("completed_weeks", []) + [week_number])
        )
        status = "completed"

    total_weeks = int(state["weeks"])
    if week_number < total_weeks:
        state["current_week"] = week_number + 1
    save_program_state(request.athlete_id, state)
    return {
        "athlete_id": request.athlete_id,
        "completed_week": week_number,
        "current_week": state["current_week"],
        "total_weeks": total_weeks,
        "completed_weeks": state.get("completed_weeks", []),
        "incomplete_weeks": state.get("incomplete_weeks", []),
        "week_status": status,
        "programme_finished": week_number >= total_weeks
        and not request.close_as_incomplete,
        "applied_load_changes": [],
        "message": "Week status saved. Workout feedback does not automatically change prescriptions or working loads.",
    }

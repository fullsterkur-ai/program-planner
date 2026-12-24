"""MongoDB persistence for accepted programmes and athlete progress."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi.encoders import jsonable_encoder

from src.core.database import get_collection
from src.ml.dataset import normalize

STATE_COLLECTION = "athlete_program_states"
PROGRAM_COLLECTION = "training_programs"


def _athlete_key(athlete_id: str) -> str:
    return normalize(athlete_id)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_program_state(athlete_id: str) -> dict[str, Any]:
    default = {
        "athlete_id": athlete_id,
        "weeks": None,
        "current_week": 1,
        "completed_weeks": [],
        "incomplete_weeks": [],
        "current_loads_kg": {},
        "planned_exercises_by_week": {},
        "prescriptions_by_week": {},
        "active_program_id": None,
        "updated_at": None,
    }

    saved = get_collection(STATE_COLLECTION).find_one(
        {"athlete_key": _athlete_key(athlete_id)},
        {"_id": 0, "athlete_key": 0},
    )

    if not isinstance(saved, dict):
        return default

    state = {**default, **saved}
    for key in (
        "current_loads_kg",
        "planned_exercises_by_week",
        "prescriptions_by_week",
    ):
        if not isinstance(state.get(key), dict):
            state[key] = {}

    for key in ("completed_weeks", "incomplete_weeks"):
        if not isinstance(state.get(key), list):
            state[key] = []

    return state


def save_program_state(athlete_id: str, state: dict[str, Any]) -> None:
    document = dict(state)
    document.pop("_id", None)

    document["athlete_id"] = athlete_id
    document["athlete_key"] = _athlete_key(athlete_id)

    document["updated_at"] = _now()


    document = jsonable_encoder(document)

    get_collection(STATE_COLLECTION).update_one(
        {"athlete_key": document["athlete_key"]},
        {"$set": document},
        upsert=True,
    )


def _get_days_per_week(plan: dict[str, Any]) -> int | None:
    weeks = plan.get("weeks", [])

    if not weeks or not isinstance(weeks[0], dict):
        return None

    sessions = weeks[0].get("sessions", [])

    if not isinstance(sessions, list):
        return None

    return len(sessions)


def accept_program(
    athlete_id: str,
    plan: dict[str, Any],
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Save the selected AI-generated programme and activate it for the athlete.

    The complete generated plan is preserved. Programme metadata is stored
    alongside it so manual and library programmes can use the same structure.
    """
    weeks = plan.get("weeks")

    if not isinstance(weeks, list) or not weeks:
        raise ValueError(
            "The accepted plan must contain a non-empty 'weeks' list."
        )

    if not all(isinstance(week, dict) for week in weeks):
        raise ValueError("Every programme week must be an object.")

    details = details or {}

    program_id = str(uuid4())

    programme_info = plan.get("programme", {})
    if not isinstance(programme_info, dict):
        programme_info = {}

    total_weeks = int(
        details.get("duration_weeks")
        or details.get("durationWeeks")
        or programme_info.get("total_weeks")
        or len(weeks)
    )

    days_per_week = (
        details.get("days_per_week")
        or details.get("daysPerWeek")
        or _get_days_per_week(plan)
    )

    equipment = details.get("equipment", [])
    if not isinstance(equipment, list):
        equipment = [equipment] if equipment else []

    # All programme sources will eventually use this same document structure.
>>>>>>> 700a0db5bdbd518fc19a8bc9c76b5a5db3daf8ab:state_store.py
    program = {
        "program_id": program_id,
        "name": details.get("name") or "AI Generated Programme",
        "source": "ai_generated",
        "created_by": details.get("created_by") or details.get("createdBy"),
        "athlete_id": athlete_id,
        "athlete_key": _athlete_key(athlete_id),
        "goal": details.get("goal") or programme_info.get("goal"),
        "level": details.get("level") or programme_info.get("level"),
        "duration_weeks": total_weeks,
        "days_per_week": days_per_week,
        "equipment": equipment,
        "description": details.get("description", ""),
        "status": "accepted",
        "plan": jsonable_encoder(plan),
        "created_at": now,
        "updated_at": now,
    }

    get_collection(PROGRAM_COLLECTION).insert_one(
        jsonable_encoder(program)
    )

    # Keep athlete progress separate from the programme definition.
    state = load_program_state(athlete_id)
    total_weeks = int(plan.get("programme", {}).get("total_weeks") or len(weeks))
    requested_week = 1
    state.update(
        {
            "weeks": total_weeks,
            "current_week": requested_week,
            "completed_weeks": [],
            "incomplete_weeks": [],
            "planned_exercises_by_week": {},
            "prescriptions_by_week": {},
            "active_program_id": program_id,
            "accepted_plan": plan,
        }
    )

    for week in weeks:
        week_no = int(week.get("week", 1))
        exercises_for_week: set[str] = set()
        prescriptions: dict[str, Any] = {}

        sessions = week.get("sessions", [])

        if not isinstance(sessions, list):
            continue

        for session in sessions:
            if not isinstance(session, dict):
                continue

            day = session.get("day")

            for exercise in session.get("exercises", []):
                if not isinstance(exercise, dict):
                    continue

                key = normalize(exercise.get("exercise_name", ""))

                if not key:
                    continue

                exercises_for_week.add(key)

                item = dict(exercise)
                item["exercise_key"] = key
                item["day"] = day

                if key in prescriptions:
                    prescriptions[key].setdefault("days", []).append(day)
                else:
                    item["days"] = [day]
                    prescriptions[key] = item

        state["planned_exercises_by_week"][str(week_no)] = sorted(
            exercises_for_week
        )

        state["prescriptions_by_week"][str(week_no)] = prescriptions

    save_program_state(athlete_id, state)

    return {
        "accepted": True,
        "program_id": program_id,
        "athlete_id": athlete_id,
        "total_weeks": total_weeks,
        "current_week": 1,
        "message": "The selected programme has been saved and activated.",
    }


def get_accepted_program(athlete_id: str) -> dict[str, Any] | None:
    state = load_program_state(athlete_id)
    program_id = state.get("active_program_id")

    if not program_id:
        return None

    program = get_collection(PROGRAM_COLLECTION).find_one(
        {
            "program_id": program_id,
            "athlete_key": _athlete_key(athlete_id),
        },
        {"_id": 0, "athlete_key": 0},
    )

    return program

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
        {"athlete_key": _athlete_key(athlete_id)}, {"_id": 0, "athlete_key": 0}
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
    document["updated_at"] = datetime.now(UTC).isoformat()
    document = jsonable_encoder(document)
    get_collection(STATE_COLLECTION).update_one(
        {"athlete_key": document["athlete_key"]}, {"$set": document}, upsert=True
    )


def accept_program(athlete_id: str, plan: dict[str, Any]) -> dict[str, Any]:
    """Persist the exact schedule selected by the athlete and activate it."""
    weeks = plan.get("weeks")
    if not isinstance(weeks, list) or not weeks:
        raise ValueError("The accepted plan must contain a non-empty 'weeks' list.")

    program_id = str(uuid4())
    now = datetime.now(UTC).isoformat()
    program = {
        "program_id": program_id,
        "athlete_id": athlete_id,
        "athlete_key": _athlete_key(athlete_id),
        "status": "accepted",
        "plan": jsonable_encoder(plan),
        "created_at": now,
    }
    get_collection(PROGRAM_COLLECTION).insert_one(program)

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
        for session in week.get("sessions", []):
            day = session.get("day")
            for exercise in session.get("exercises", []):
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
        state["planned_exercises_by_week"][str(week_no)] = sorted(exercises_for_week)
        state["prescriptions_by_week"][str(week_no)] = prescriptions

    save_program_state(athlete_id, state)
    return {
        "accepted": True,
        "program_id": program_id,
        "athlete_id": athlete_id,
        "total_weeks": total_weeks,
        "current_week": requested_week,
        "message": "The selected programme has been saved and activated.",
    }


def get_accepted_program(athlete_id: str) -> dict[str, Any] | None:
    state = load_program_state(athlete_id)
    program_id = state.get("active_program_id")
    if not program_id:
        return None
    program = get_collection(PROGRAM_COLLECTION).find_one(
        {"program_id": program_id, "athlete_key": _athlete_key(athlete_id)},
        {"_id": 0},
    )
    return program

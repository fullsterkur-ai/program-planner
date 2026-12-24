
from datetime import datetime, timezone
from bson import ObjectId
from fastapi.encoders import jsonable_encoder
from state_store import accept_program
from database import get_collection

PROGRAM_COLLECTION = "training_programs"
STATE_COLLECTION = "user_program_states"


def now():
    return datetime.now(timezone.utc).isoformat()


def save_program(
    user_id: str,
    name: str,
    source: str,
    plan: dict,
    source_program_id: str | None = None,
):
    if not user_id or user_id == "demo-athlete":
        raise ValueError("Authenticated user ID is required.")
    
    if source not in ("expert", "generated", "manual"):
        raise ValueError("Invalid programme source.")

    weeks = plan.get("weeks")

    if not isinstance(weeks, list) or not weeks:
        raise ValueError("Programme must contain at least one week.")

    for week in weeks:
        if not isinstance(week.get("sessions"), list):
            raise ValueError("Every week must contain sessions.")

    document = {
        "user_id": user_id,
        "name": name.strip(),
        "source": source,
        "source_program_id": source_program_id,
        "plan": jsonable_encoder(plan),
        "created_at": now(),
        "updated_at": now(),
    }

    result = get_collection(PROGRAM_COLLECTION).insert_one(document)

    document["_id"] = str(result.inserted_id)
    return document


def get_user_programs(user_id: str):
    if not user_id:
        return []

    collection = get_collection(PROGRAM_COLLECTION)

    programmes = collection.find({
        "$or": [
            {"athlete_id": user_id},
            {"athlete_key": user_id}
        ],
        "status": "accepted"
    }).sort("created_at", -1)

    state = get_active_state(user_id)
    active_id = state.get("active_program_id") if state else None

    result = []

    for program in programmes:
        program["_id"] = str(program["_id"])

        program["is_active"] = (
            program["_id"] == str(active_id)
            if active_id
            else False
        )

        result.append(program)

    return result

def get_user_program(user_id: str, program_id: str):
    if not ObjectId.is_valid(program_id):
        return None

    program = get_collection(PROGRAM_COLLECTION).find_one({
        "_id": ObjectId(program_id),
        "$or": [
            {"athlete_id": user_id},
            {"athlete_key": user_id}
        ],
        "status": "accepted"
    })

    if program:
        program["_id"] = str(program["_id"])

    return program

def get_active_state(user_id: str):
    return get_collection(STATE_COLLECTION).find_one(
        {"user_id": user_id},
        {"_id": 0}
    )


def activate_program(user_id: str, program_id: str):
    program = get_user_program(user_id, program_id)

    if not program:
        return None

    # Register the selected schedule with the existing
    # athlete progression and workout feedback system.
    progression = accept_program(user_id, program["plan"])

    get_collection(STATE_COLLECTION).update_one(
        {"user_id": user_id},
        {
            "$set": {
                "user_id": user_id,
                "active_program_id": program_id,
                "progression_program_id": progression["program_id"],
                "current_week": 1,
                "completed_sessions": [],
                "updated_at": now(),
            }
        },
        upsert=True,
    )

    return {
        "message": "Programme activated successfully.",
        "program_id": program_id,
    }


def get_active_program(user_id: str):
    state = get_active_state(user_id)

    if not state or not state.get("active_program_id"):
        return None

    program = get_user_program(
        user_id,
        state["active_program_id"]
    )

    if not program:
        return None

    weeks = program["plan"].get("weeks", [])
    completed = set(state.get("completed_sessions", []))

    current_week = state.get("current_week", 1)

    for week in weeks:
        week_number = int(week.get("week", 1))

        if week_number < current_week:
            continue

        sessions = week.get("sessions", [])

        for session in sessions:
            day = session.get("day", 1)
            session_key = f"{week_number}-{day}"

            if session_key not in completed:
                return {
                    "program": program,
                    "current_week": week_number,
                    "next_session": session,
                    "next_session_key": session_key,
                    "completed_sessions": list(completed),
                    "is_completed": False,
                }

    return {
        "program": program,
        "current_week": current_week,
        "next_session": None,
        "next_session_key": None,
        "completed_sessions": list(completed),
        "is_completed": True,
    }


def complete_active_session(user_id: str, session_key: str):
    active = get_active_program(user_id)

    if not active or active["is_completed"]:
        return None

    if active["next_session_key"] != session_key:
        raise ValueError("This is not the next scheduled session.")

    state = get_active_state(user_id)
    completed = state.get("completed_sessions", [])

    if session_key not in completed:
        completed.append(session_key)

    week_number = int(session_key.split("-")[0])

    get_collection(STATE_COLLECTION).update_one(
        {"user_id": user_id},
        {
            "$set": {
                "completed_sessions": completed,
                "current_week": week_number,
                "updated_at": now(),
            }
        }
    )

    return get_active_program(user_id)


def delete_user_program(user_id: str, program_id: str):
    if not ObjectId.is_valid(program_id):
        return False

    result = get_collection(PROGRAM_COLLECTION).delete_one({
        "_id": ObjectId(program_id),
        "$or": [
            {"athlete_id": user_id},
            {"athlete_key": user_id}
        ],
        "status": "accepted"
    })

    if result.deleted_count == 0:
        return False

    get_collection(STATE_COLLECTION).update_one(
        {
            "user_id": user_id,
            "active_program_id": program_id,
        },
        {
            "$set": {
                "active_program_id": None,
                "current_week": 1,
                "completed_sessions": [],
                "updated_at": now(),
            }
        }
    )

    return True

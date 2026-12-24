from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from candidate_generator import generate_and_evaluate_candidates
from candidate_schemas import CandidateGenerationRequest
from database import connect_database
from dataset import MODEL_PATH, PROCESSED_DATA_PATH
from feedback_service import complete_week, get_training_history, record_workout_feedback
from planner import make_plan
from schemas import AcceptPlanRequest, AthleteInput, CompleteWeekRequest, WorkoutFeedback
from state_store import accept_program, get_accepted_program, load_program_state
from dataset import load_dataset
from schemas import (
    SaveUserProgramRequest,
    ActivateUserProgramRequest,
    CompleteSessionRequest,
)
from internal_auth import get_authenticated_user

from user_program_store import (
    save_program,
    get_user_programs,
    get_user_program,
    activate_program,
    get_active_program,
    complete_active_session,
    delete_user_program,
) 
ROOT = Path(__file__).resolve().parent

app = FastAPI(title="Periodization Engine API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:3000", "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_database_connection():
    connect_database()

@app.get("/")
def service_info():
    return {"service": "Periodization Engine", "version": "0.2.0"}

@app.get("/health")
def health():
    try:
        connect_database()
        dataset_ok = PROCESSED_DATA_PATH.exists()
        model_ok = MODEL_PATH.exists()
        return {
            "status": "ok" if dataset_ok and model_ok else "degraded",
            "database_connected": True,
            "processed_dataset_exists": dataset_ok,
            "prescription_model_exists": model_ok,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Backend dependency check failed: {exc}") from exc

@app.post("/generate-plan")
def generate_plan(
    athlete: AthleteInput,
    user_id: str = Depends(get_authenticated_user),
):
    return make_plan(athlete, user_id)

@app.post("/generate-candidates")
def generate_candidates(
    request: CandidateGenerationRequest,
    user_id: str = Depends(get_authenticated_user),
):
    return generate_and_evaluate_candidates(request)

@app.post("/accept-plan")
def accept_plan_endpoint(
    request: AcceptPlanRequest,
    user_id: str = Depends(get_authenticated_user),
):
    try:
        return accept_program(user_id, request.plan)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/accepted-program")
def accepted_program_endpoint(
    user_id: str = Depends(get_authenticated_user),
):
    program = get_accepted_program(user_id)

    if program is None:
        raise HTTPException(
            status_code=404,
            detail="No accepted programme was found for this athlete.",
        )

    return program


@app.get("/programme-progress")
def programme_progress_endpoint(
    user_id: str = Depends(get_authenticated_user),
):
    state = load_program_state(user_id)

    if not state.get("active_program_id"):
        raise HTTPException(
            status_code=404,
            detail="No accepted programme was found for this athlete.",
        )

    return state

@app.post("/workout-feedback")
def workout_feedback_endpoint(
    feedback: WorkoutFeedback,
    user_id: str = Depends(get_authenticated_user),
):
    return record_workout_feedback(feedback, user_id)


@app.post("/complete-week")
def complete_week_endpoint(
    request: CompleteWeekRequest,
    user_id: str = Depends(get_authenticated_user),
):
    return complete_week(request, user_id)


@app.get("/training-history")
def training_history_endpoint(
    limit: int = 100,
    user_id: str = Depends(get_authenticated_user),
):
    return get_training_history(user_id, limit)


@app.get("/my-programmes")
def my_programmes(
    user_id: str = Depends(get_authenticated_user),
):
    return {"programmes": get_user_programs(user_id)}


@app.get("/my-programmes/{program_id}")
def my_programme(
    program_id: str,
    user_id: str = Depends(get_authenticated_user),
):
    program = get_user_program(user_id, program_id)

    if not program:
        raise HTTPException(status_code=404, detail="Programme not found")

    return {"programme": program}


@app.post("/my-programmes")
def create_my_programme(
    request: SaveUserProgramRequest,
    user_id: str = Depends(get_authenticated_user),
):
    try:
        program = save_program(
            user_id=user_id,
            name=request.name,
            source=request.source,
            plan=request.plan,
            source_program_id=request.source_program_id,
        )
        return {"programme": program}

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.delete("/my-programmes/{program_id}")
def remove_my_programme(
    program_id: str,
    user_id: str = Depends(get_authenticated_user),
):
    if not delete_user_program(user_id, program_id):
        raise HTTPException(status_code=404, detail="Programme not found")

    return {"message": "Programme deleted successfully."}


@app.put("/active-programme")
def activate_my_programme(
    request: ActivateUserProgramRequest,
    user_id: str = Depends(get_authenticated_user),
):
    result = activate_program(user_id, request.program_id)

    if not result:
        raise HTTPException(status_code=404, detail="Programme not found")

    return result


@app.get("/active-programme")
def active_programme(
    user_id: str = Depends(get_authenticated_user),
):
    result = get_active_program(user_id)

    if not result:
        raise HTTPException(
            status_code=404,
            detail="No active programme found."
        )

    return result


@app.post("/active-programme/complete-session")
def complete_session(
    request: CompleteSessionRequest,
    user_id: str = Depends(get_authenticated_user),
):
    try:
        result = complete_active_session(
            user_id,
            request.session_key,
        )

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="No active programme found."
            )

        return result

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

@app.post("/generate-full-plan")
def generate_full_plan(
    athlete: AthleteInput,
    user_id: str = Depends(get_authenticated_user),
):
    complete_weeks = []
    result = None

    for week_number in range(1, athlete.weeks + 1):
        weekly_athlete = athlete.model_copy(
            update={"week_number": week_number}
        )

        weekly_result = make_plan(weekly_athlete, user_id)

        if result is None:
            result = weekly_result

        complete_weeks.extend(weekly_result.get("weeks", []))

    result["weeks"] = complete_weeks
    result["programme"]["total_weeks"] = athlete.weeks
    result["programme"]["requested_week"] = None

    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8002, reload=True)

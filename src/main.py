from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.core.candidate_generator import generate_and_evaluate_candidates
from src.core.database import connect_database
from src.schemas.accept_plan_request import AcceptPlanRequest
from src.schemas.athlete_input import AthleteInput
from src.schemas.candidate import CandidateGenerationRequest
from src.schemas.complete_week_request import CompleteWeekRequest
from src.schemas.workout_feedback import WorkoutFeedback
from src.services.feedback_service import (
    complete_week,
    get_training_history,
    record_workout_feedback,
)

from .services.planner import make_plan
from .services.state_store import (
    accept_program,
    get_accepted_program,
    load_program_state,
)

ROOT = Path(__file__).resolve().parent

app = FastAPI(title="Periodization Engine API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_database_connection():
    connect_database()


@app.get("/health")
def health():
    try:
        return {"status": "ok"}
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Backend dependency check failed: {exc}"
        ) from exc


@app.get("/")
def service_info():
    return {"service": "Periodization Engine", "version": "0.2.0"}


@app.post("/generate-plan")
def generate_plan(athlete: AthleteInput):
    return make_plan(athlete)


@app.post("/generate-candidates")
def generate_candidates(request: CandidateGenerationRequest):
    return generate_and_evaluate_candidates(request)


@app.post("/accept-plan")
def accept_plan_endpoint(request: AcceptPlanRequest):
    try:
        return accept_program(request.athlete_id, request.plan)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/accepted-program/{athlete_id}")
def accepted_program_endpoint(athlete_id: str):
    program = get_accepted_program(athlete_id)
    if program is None:
        raise HTTPException(
            status_code=404, detail="No accepted programme was found for this athlete."
        )
    return program


@app.get("/programme-progress/{athlete_id}")
def programme_progress_endpoint(athlete_id: str):
    state = load_program_state(athlete_id)
    if not state.get("active_program_id"):
        raise HTTPException(
            status_code=404, detail="No accepted programme was found for this athlete."
        )
    return state


@app.post("/workout-feedback")
def workout_feedback_endpoint(feedback: WorkoutFeedback):
    return record_workout_feedback(feedback)


@app.post("/complete-week")
def complete_week_endpoint(request: CompleteWeekRequest):
    return complete_week(request)


@app.get("/training-history/{athlete_id}")
def training_history_endpoint(athlete_id: str, limit: int = 100):
    return get_training_history(athlete_id, limit)


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8002, reload=True)

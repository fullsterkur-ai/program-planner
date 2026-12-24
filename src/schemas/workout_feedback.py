from pydantic import BaseModel, Field


class WorkoutFeedback(BaseModel):
    athlete_id: str
    exercise_name: str
    goal: str = "strength"
    experience: str = "beginner"
    week_number: int = Field(..., ge=1, le=12)

    # Prescription details supplied by the client.
    # The backend must verify these against the saved plan.
    planned_sets: int = Field(..., ge=1)

    planned_reps: int | None = Field(default=None, ge=1)
    planned_duration_seconds: int | None = Field(default=None, ge=1)

    # Actual workout performance.
    completed_sets: int = Field(..., ge=0)

    average_completed_reps: float | None = Field(
        default=None,
        ge=0,
    )

    average_completed_duration_seconds: float | None = Field(
        default=None,
        ge=0,
    )

    # Retained for compatibility with the current decision rules.
    effort: int = Field(..., ge=1, le=10)

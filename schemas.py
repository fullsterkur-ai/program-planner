from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, root_validator
from typing import Literal
from pydantic import BaseModel, Field


class SaveUserProgramRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    source: Literal["expert", "generated", "manual"]
    source_program_id: str | None = None
    plan: dict


class ActivateUserProgramRequest(BaseModel):
    program_id: str


class CompleteSessionRequest(BaseModel):
    session_key: str
    
class CompleteWeekRequest(BaseModel):
    athlete_id: str
    week_number: int = Field(..., ge=1, le=12)
    close_as_incomplete: bool = False


class AthleteInput(BaseModel):
    athlete_id: str = Field(default="demo-athlete")
    goal: str = Field(default="strength")
    sport: Literal["powerlifting"] | None = None
        # Optional competition and performance objective
    competition_date: date | None = None
    target_exercise: str | None = None

    target_metric: Literal[
        "one_rep_max",
        "repetitions_at_load",
        "hold_duration",
        "completion_time",
    ] | None = None

    current_performance: float | None = Field(default=None, gt=0)
    target_performance: float | None = Field(default=None, gt=0)

    # Used when measuring repetitions at a specified load
    target_load: float | None = Field(default=None, gt=0)
    target_load_unit: Literal["kg", "lb"] | None = None

    # kg or lb for load-based targets; reps or seconds for other metrics
    performance_unit: str | None = None
    experience: str = Field(default="beginner")
    equipment: str = Field(default="Full Gym")

    days_per_week: int = Field(default=3, ge=2, le=6)
    weeks: int = Field(default=8, ge=4, le=12)
    week_number: int | None = Field(default=None, ge=1, le=12)

    exercises_per_session: int = Field(default=5, ge=3, le=8)
    starting_loads_kg: dict[str, float] = Field(default_factory=dict)

    fatigue: int = Field(default=3, ge=1, le=10)
    performance_declining: bool = False

    simulation_completed_all_sets: bool = True
    simulation_completed_target_reps: bool = True
    simulation_effort: int = Field(default=6, ge=1, le=10)

    excluded_exercises: list[str] = Field(default_factory=list)
    restriction_notes: str = ""
    @root_validator(skip_on_failure=True)
    def validate_competition_target(cls, values):
        goal = str(values.get("goal", "")).strip().lower()
        sport = values.get("sport")
        competition_date = values.get("competition_date")

        if goal == "competition":
            if sport is None:
                raise ValueError(
                    "Competition training requires a sport selection."
                )

            if sport != "powerlifting":
                raise ValueError(
                    "Currently supported competition sport: powerlifting."
                )

            if competition_date is None:
                raise ValueError(
                    "Powerlifting preparation requires a competition date."
                )

        elif sport is not None:
            raise ValueError(
                "Sport selection is only available for Competition training."
            )
        target_fields = [
            "target_exercise",
            "target_metric",
            "current_performance",
            "target_performance",
            "target_load",
            "target_load_unit",
            "performance_unit",
        ]

        # Allow ordinary training without a performance target.
        has_target_details = any(
            values.get(field) is not None
            for field in target_fields
        )

        if not has_target_details:
            return values

        # Require the core target details when a target is started.
        required_fields = [
            "target_exercise",
            "target_metric",
            "current_performance",
            "target_performance",
            "performance_unit",
        ]

        missing = [
            field for field in required_fields
            if values.get(field) is None
        ]

        if missing:
            raise ValueError(
                "A performance target requires: "
                + ", ".join(missing)
            )

        exercise = values["target_exercise"]
        metric = values["target_metric"]
        current = values["current_performance"]
        target = values["target_performance"]
        unit = values["performance_unit"]

        if not exercise.strip():
            raise ValueError("target_exercise cannot be blank.")

        if metric == "one_rep_max":
            if unit not in ("kg", "lb"):
                raise ValueError(
                    "A one_rep_max target must use kg or lb."
                )
            if target <= current:
                raise ValueError(
                    "The target 1RM must exceed current performance."
                )

        elif metric == "repetitions_at_load":
            if unit != "reps":
                raise ValueError(
                    "A repetitions_at_load target must use 'reps'."
                )
            if values.get("target_load") is None:
                raise ValueError(
                    "repetitions_at_load requires target_load."
                )
            if values.get("target_load_unit") not in ("kg", "lb"):
                raise ValueError(
                    "Specify target_load_unit as kg or lb."
                )
            if not current.is_integer() or not target.is_integer():
                raise ValueError(
                    "Repetition targets must be whole numbers."
                )
            if target <= current:
                raise ValueError(
                    "Target repetitions must exceed current repetitions."
                )

        elif metric == "hold_duration":
            if unit != "seconds":
                raise ValueError(
                    "A hold_duration target must use 'seconds'."
                )
            if target <= current:
                raise ValueError(
                    "Target hold duration must exceed current duration."
                )

        elif metric == "completion_time":
            if unit not in ("seconds", "minutes"):
                raise ValueError(
                    "A completion_time target must use "
                    "'seconds' or 'minutes'."
                )
            if target >= current:
                raise ValueError(
                    "Target completion time must be lower than current time."
                )

        return values
    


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


class AcceptPlanRequest(BaseModel):
    athlete_id: str = Field(..., min_length=1)
    plan: dict

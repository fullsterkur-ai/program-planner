from pydantic import BaseModel, Field

from .athlete_input import AthleteInput


class CandidateGenerationRequest(BaseModel):
    athlete: AthleteInput
    candidate_count: int = Field(default=10, ge=2, le=30)
    simulation_trials: int = Field(default=10000, ge=1000, le=100000)
    feasibility_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    set_completion_probability: float = Field(default=0.85, ge=0.0, le=1.0)
    random_seed: int = 42

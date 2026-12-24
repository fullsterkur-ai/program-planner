from pydantic import BaseModel, Field


class AcceptPlanRequest(BaseModel):
    athlete_id: str = Field(..., min_length=1)
    plan: dict

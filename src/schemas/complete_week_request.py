from pydantic import BaseModel, Field


class CompleteWeekRequest(BaseModel):
    athlete_id: str
    week_number: int = Field(..., ge=1, le=12)
    close_as_incomplete: bool = False

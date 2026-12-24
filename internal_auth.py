import os
import secrets

from bson import ObjectId
from fastapi import Header, HTTPException


def get_authenticated_user(
    x_user_id: str | None = Header(default=None),
    x_internal_token: str | None = Header(default=None),
) -> str:
    expected_token = os.getenv("PERIODIZATION_INTERNAL_TOKEN", "")

    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail="Internal authentication is not configured.",
        )

    if not x_internal_token or not secrets.compare_digest(
        x_internal_token, expected_token
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
        )

    if not x_user_id or not ObjectId.is_valid(x_user_id):
        raise HTTPException(
            status_code=401,
            detail="Invalid user identity",
        )

    return str(ObjectId(x_user_id))

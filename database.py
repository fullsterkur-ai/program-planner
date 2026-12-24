"""MongoDB connection shared by programme state and workout history."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

_client = None
_database = None


def connect_database():
    global _client, _database
    uri = os.getenv("MONGO_URI", "").strip()
    if not uri:
        raise RuntimeError("MONGO_URI is not configured. Add it to the backend .env file.")
    if _client is None:
        try:
            from pymongo import MongoClient
        except ImportError as exc:
            raise RuntimeError("Install backend dependencies with: pip install -r requirements.txt") from exc
        _client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        _client.admin.command("ping")
        _database = _client.get_default_database()
        if _database is None:
            raise RuntimeError("MONGO_URI must include a database name, e.g. /fitness_app")
        _database["athlete_program_states"].create_index("athlete_key", unique=True)
        _database["workout_feedback"].create_index(
            [("athlete_key", 1), ("program_id", 1), ("exercise_key", 1), ("week_number", 1)], unique=True
        )
        _database["training_programs"].create_index(
            [("athlete_key", 1), ("created_at", -1)]
        )
        _database["user_programs"].create_index(
                [("user_id", 1), ("created_at", -1)]
            )

        _database["user_program_states"].create_index(
                [("user_id", 1)],
                unique=True
        )
    return _database


def get_collection(name: str):
    if _database is None:
        connect_database()
    return _database[name]


def close_database() -> None:
    global _client, _database
    if _client is not None:
        _client.close()
    _client = None
    _database = None

import pytest
from fastapi.testclient import TestClient

from src import main
from src.services import feedback_service, state_store


class FakeCursor(list):
    def sort(self, key, direction):
        super().sort(key=lambda item: item.get(key, ""), reverse=direction < 0)
        return self

    def limit(self, count):
        return FakeCursor(self[:count])


class FakeCollection:
    def __init__(self):
        self.documents = []

    def find_one(self, query, projection=None):
        for document in self.documents:
            if all(document.get(key) == value for key, value in query.items()):
                return dict(document)
        return None

    def update_one(self, query, update, upsert=False):
        document = self.find_one(query)
        if document is None:
            document = dict(query)
            self.documents.append(document)
        document.update(update.get("$set", {}))
        return type("Result", (), {"upserted_id": "new" if upsert else None})()

    def insert_one(self, document):
        self.documents.append(dict(document))

    def delete_one(self, query):
        self.documents = [
            d
            for d in self.documents
            if not all(d.get(k) == v for k, v in query.items())
        ]

    def find(self, query, projection=None):
        results = [
            dict(d)
            for d in self.documents
            if all(d.get(k) == v for k, v in query.items())
        ]
        if projection:
            included = {k for k, v in projection.items() if v == 1}
            excluded = {k for k, v in projection.items() if v == 0}
            if included:
                results = [
                    {k: v for k, v in d.items() if k in included} for d in results
                ]
            else:
                results = [
                    {k: v for k, v in d.items() if k not in excluded} for d in results
                ]
        return FakeCursor(results)


@pytest.fixture
def client(monkeypatch):
    collections = {
        name: FakeCollection()
        for name in ("athlete_program_states", "training_programs", "workout_feedback")
    }
    monkeypatch.setattr(main, "connect_database", lambda: None)
    monkeypatch.setattr(state_store, "get_collection", lambda name: collections[name])
    monkeypatch.setattr(
        feedback_service, "get_collection", lambda name: collections[name]
    )
    monkeypatch.setattr(
        main,
        "make_plan",
        lambda athlete: {
            "athlete": athlete.model_dump(mode="json"),
            "weeks": [{"week": 1, "sessions": []}],
        },
    )
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_generate_ordinary_plan(client):
    payload = {
        "athlete_id": "pytest-ordinary",
        "goal": "strength",
        "experience": "beginner",
        "equipment": "Full Gym",
        "days_per_week": 3,
        "weeks": 8,
        "exercises_per_session": 5,
    }
    response = client.post("/generate-plan", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["weeks"], list) and data["weeks"]
    assert "competition" not in data


def test_invalid_days_per_week(client):
    response = client.post(
        "/generate-plan",
        json={"athlete_id": "pytest-invalid", "days_per_week": 1, "weeks": 8},
    )
    assert response.status_code == 422


def test_invalid_week_count(client):
    response = client.post(
        "/generate-plan",
        json={"athlete_id": "pytest-invalid-weeks", "days_per_week": 3, "weeks": 13},
    )
    assert response.status_code == 422


def test_accept_programme_and_save_history_without_adaptation(client):
    plan = {
        "candidate_id": "candidate-01",
        "weeks": [
            {
                "week": week,
                "sessions": [
                    {
                        "day": 1,
                        "exercises": [
                            {
                                "exercise_name": "Bench Press",
                                "sets": 3,
                                "reps": 8,
                                "prescription_type": "reps",
                            }
                        ],
                    }
                ],
            }
            for week in range(1, 5)
        ],
    }
    accepted = client.post(
        "/accept-plan", json={"athlete_id": "pytest-athlete", "plan": plan}
    )
    assert accepted.status_code == 200
    assert accepted.json()["accepted"] is True

    feedback = client.post(
        "/workout-feedback",
        json={
            "athlete_id": "pytest-athlete",
            "exercise_name": "Bench Press",
            "week_number": 1,
            "planned_sets": 3,
            "planned_reps": 8,
            "completed_sets": 3,
            "average_completed_reps": 8,
            "effort": 6,
        },
    )
    assert feedback.status_code == 200
    assert feedback.json()["plan_changed"] is False
    assert feedback.json()["adaptive_state_saved"] is False

    history = client.get("/training-history/pytest-athlete")
    assert history.status_code == 200
    assert history.json()["count"] == 1

    completed = client.post(
        "/complete-week",
        json={
            "athlete_id": "pytest-athlete",
            "week_number": 1,
        },
    )
    assert completed.status_code == 200
    assert completed.json()["current_week"] == 2

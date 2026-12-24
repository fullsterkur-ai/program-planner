import unittest
from unittest.mock import patch

import pandas as pd

from src.core.candidate_generator import _build_candidate
from src.schemas.athlete_input import AthleteInput


class CandidateGenerationTests(unittest.TestCase):
    def setUp(self):
        self.athlete = AthleteInput(
            athlete_id="test-only",
            goal="strength",
            experience="beginner",
            equipment="Full Gym",
            days_per_week=2,
            weeks=4,
            exercises_per_session=3,
        )
        self.catalogue = pd.DataFrame(
            [
                {
                    "exercise_name": f"Exercise {i}",
                    "sets": 3,
                    "prescription_type": "reps",
                    "reps": 8,
                    "duration_seconds": None,
                    "dataset_intensity_0_10": 7.0,
                }
                for i in range(10)
            ]
        )
        self.schedule = [
            {
                "week": 1,
                "phase": "Accumulation",
                "is_deload": False,
                "phase_note": "test",
                "set_multiplier": 1.0,
            },
            {
                "week": 2,
                "phase": "Intensification",
                "is_deload": False,
                "phase_note": "test",
                "set_multiplier": 1.0,
            },
            {
                "week": 3,
                "phase": "Accumulation",
                "is_deload": False,
                "phase_note": "test",
                "set_multiplier": 1.0,
            },
            {
                "week": 4,
                "phase": "Realization",
                "is_deload": False,
                "phase_note": "test",
                "set_multiplier": 1.0,
            },
        ]

    @patch("src.core.candidate_generator.predict_prescription", return_value=None)
    def test_full_duration_is_generated_without_state_store(self, _predict):
        candidate = _build_candidate(self.athlete, self.catalogue, self.schedule, 1, 42)
        self.assertEqual(len(candidate["weeks"]), 4)
        self.assertEqual(len(candidate["weeks"][0]["sessions"]), 2)
        for week in candidate["weeks"]:
            for session in week["sessions"]:
                self.assertEqual(len(session["exercises"]), 3)
        self.assertIsNone(candidate["goal_suitability"])
        self.assertEqual(candidate["goal_suitability_status"], "not_assessed")

    @patch("src.core.candidate_generator.predict_prescription", return_value=None)
    def test_seed_reproduces_same_exercise_selection(self, _predict):
        first = _build_candidate(self.athlete, self.catalogue, self.schedule, 1, 123)
        second = _build_candidate(self.athlete, self.catalogue, self.schedule, 1, 123)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()

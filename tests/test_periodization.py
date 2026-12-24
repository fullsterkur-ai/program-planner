import numpy as np
import pandas as pd
import pytest

import src.ml.train_model as tm


def make_synthetic_data(rows=80):
    """Create a small, reproducible dataset for ML smoke tests."""
    data = []

    for i in range(rows):
        data.append(
            {
                "goal": ["strength", "hypertrophy"][i % 2],
                "experience": ["beginner", "intermediate"][i % 2],
                "equipment": ["full gym", "at home"][i % 2],
                "exercise_name": ["Bench Press", "Squat", "Row", "Deadlift"][i % 4],
                "program_length": 8 + (i % 5),
                "time_per_workout": 45 + (i % 30),
                "week": 1 + (i % 8),
                "day": 1 + (i % 4),
                "sets": 2 + (i % 4),
                "reps": 5 + (i % 10),
                "title": f"Programme {i // 4}",
            }
        )

    return pd.DataFrame(data)


def test_prepare_data_cleans_repetition_targets(tmp_path, monkeypatch):
    """Negative and zero repetitions must not become rep-count targets."""
    csv_path = tmp_path / "sample.csv"

    pd.DataFrame(
        [
            {
                "title": "Programme A",
                "exercise_name": "Bench Press",
                "sets": 3,
                "reps": 10,
                "goal": "Powerlifting",
                "level": "Intermediate",
                "equipment": "Full Gym",
            },
            {
                "title": "Programme B",
                "exercise_name": "Timed Plank",
                "sets": 3,
                "reps": -30,
                "goal": "Bodybuilding",
                "level": "Beginner",
                "equipment": "At Home",
            },
            {
                "title": "Programme C",
                "exercise_name": "Squat",
                "sets": 4,
                "reps": 0,
                "goal": "Strength",
                "level": "Advanced",
                "equipment": "Full Gym",
            },
            {
                "title": "Programme D",
                "exercise_name": "Invalid Exercise",
                "sets": 0,
                "reps": 8,
                "goal": "Strength",
                "level": "Beginner",
                "equipment": "Full Gym",
            },
        ]
    ).to_csv(csv_path, index=False)

    monkeypatch.setattr(tm, "DATA_PATH", csv_path)

    result = tm.prepare_data()

    assert len(result) == 3
    assert result.loc[result["exercise_name"] == "Bench Press", "reps"].iloc[0] == 10

    assert pd.isna(result.loc[result["exercise_name"] == "Timed Plank", "reps"].iloc[0])

    assert pd.isna(result.loc[result["exercise_name"] == "Squat", "reps"].iloc[0])


def test_random_forest_pipeline_trains_and_predicts():
    """The actual pipeline should fit and return finite predictions."""
    df = make_synthetic_data()

    model = tm.build_pipeline(n_estimators=5)
    model.fit(df[tm.FEATURES], df["sets"])

    predictions = model.predict(df[tm.FEATURES])

    assert len(predictions) == len(df)
    assert np.isfinite(predictions).all()


def test_pipeline_handles_unseen_categories():
    """Unknown categories should not break OneHotEncoder prediction."""
    df = make_synthetic_data()

    model = tm.build_pipeline(n_estimators=5)
    model.fit(df[tm.FEATURES], df["reps"])

    unseen = df[tm.FEATURES].iloc[:2].copy()
    unseen["goal"] = "previously unseen goal"
    unseen["exercise_name"] = "Previously Unseen Exercise"

    predictions = model.predict(unseen)

    assert len(predictions) == 2
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("target", ["sets", "reps"])
def test_baseline_metrics_are_finite_and_nonnegative(target):
    """Baseline metrics must be valid for both regression targets."""
    df = make_synthetic_data()

    train = df.iloc[:60]
    test = df.iloc[60:]

    results = tm.evaluate_baselines(train, test, target)

    assert "global_median" in results
    assert "exercise_goal_median" in results

    for metrics in results.values():
        assert np.isfinite(metrics["mae"])
        assert np.isfinite(metrics["rmse"])
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0


def test_programme_titles_do_not_overlap_between_splits():
    """The group split must keep each programme title in one partition."""
    from sklearn.model_selection import GroupShuffleSplit

    df = make_synthetic_data()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=tm.RANDOM_STATE,
    )

    train_pos, test_pos = next(splitter.split(df, groups=df["title"]))

    train_titles = set(df.iloc[train_pos]["title"])
    test_titles = set(df.iloc[test_pos]["title"])

    assert train_titles.isdisjoint(test_titles)
    assert len(train_pos) > 0
    assert len(test_pos) > 0

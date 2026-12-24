"""Generate and evaluate full-programme candidates without saving athlete state.

Important: goal suitability is deliberately NOT scored here. The current
project does not yet have a validated, goal-specific suitability rubric.
Candidates are filtered by simulated execution feasibility only and returned
with an explicit suitability-review status.
"""

from __future__ import annotations

import math
import random
from datetime import date
from typing import Any

import pandas as pd
from fastapi import HTTPException

from src.core.simulation_engine import simulate_plan
from src.ml.dataset import (
    candidate_rows,
    load_dataset,
    normalize,
    predict_prescription,
    summarize_exercises,
)
from src.schemas.candidate import CandidateGenerationRequest
from src.schemas.execution_model import ExecutionAssumption
from src.services.periodization import make_competition_schedule, make_week_schedule


def _get_catalogue(athlete) -> tuple[pd.DataFrame, str]:
    try:
        df = load_dataset()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    catalogue = summarize_exercises(candidate_rows(df, athlete))
    note = "Exercise candidates were filtered using available programme metadata."
    if catalogue.empty:
        catalogue = summarize_exercises(df)
        note = (
            "Metadata filtering returned no usable exercises; the overall "
            "dataset catalogue was used instead."
        )
    if catalogue.empty:
        raise HTTPException(
            status_code=422, detail="No usable exercises found in the dataset."
        )

    excluded = {normalize(x) for x in athlete.excluded_exercises}
    if excluded:
        catalogue = catalogue[~catalogue["exercise_name"].map(normalize).isin(excluded)]

    if athlete.competition_date is not None:
        target = normalize(athlete.target_exercise or "")
        matches = catalogue["exercise_name"].map(normalize).eq(target)
        if not target or not matches.any():
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Target exercise '{athlete.target_exercise}' was not found "
                    "in the eligible catalogue. Check the exact dataset name and exclusions."
                ),
            )
        catalogue = pd.concat(
            [catalogue[matches], catalogue[~matches]], ignore_index=True
        )

    catalogue = catalogue.reset_index(drop=True)
    if catalogue.empty:
        raise HTTPException(
            status_code=422, detail="No exercises remain after exclusions."
        )
    return catalogue, note


def _schedule_for(athlete) -> list[dict[str, Any]]:
    if athlete.competition_date is not None:
        if athlete.competition_date < date.today():
            raise HTTPException(
                status_code=422, detail="The competition date is in the past."
            )
        return make_competition_schedule(
            weeks=athlete.weeks,
            competition_date=athlete.competition_date,
            fatigue=athlete.fatigue,
            performance_declining=athlete.performance_declining,
        )
    return make_week_schedule(
        weeks=athlete.weeks,
        fatigue=athlete.fatigue,
        performance_declining=athlete.performance_declining,
    )


def _build_candidate(
    athlete,
    catalogue: pd.DataFrame,
    schedule: list[dict[str, Any]],
    candidate_index: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    required = athlete.days_per_week * athlete.exercises_per_session
    if len(catalogue) < athlete.exercises_per_session:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Only {len(catalogue)} eligible exercises are available; "
                f"at least {athlete.exercises_per_session} are needed per session."
            ),
        )

    # Each candidate has a randomized exercise pool. Session assignments are
    # sampled from that pool, avoiding duplicate exercises within a session.
    pool_size = min(len(catalogue), max(required, athlete.exercises_per_session * 2))
    if athlete.competition_date is not None:
        target_key = normalize(athlete.target_exercise or "")
        target_mask = catalogue["exercise_name"].map(normalize).eq(target_key)
        target_row = catalogue[target_mask].iloc[[0]]
        remaining = catalogue[~target_mask]
        extra_count = max(0, pool_size - 1)
        extra_indices = rng.sample(
            range(len(remaining)), min(extra_count, len(remaining))
        )
        pool = pd.concat([target_row, remaining.iloc[extra_indices]], ignore_index=True)
    else:
        pool_indices = rng.sample(range(len(catalogue)), pool_size)
        pool = catalogue.iloc[pool_indices].reset_index(drop=True)
    weeks_out = []

    for week_info in schedule:
        sessions = []
        for day_no in range(1, athlete.days_per_week + 1):
            if athlete.competition_date is not None and day_no == 1:
                target_key = normalize(athlete.target_exercise or "")
                target_mask = pool["exercise_name"].map(normalize).eq(target_key)
                target_row = pool[target_mask]
                other_rows = pool[~target_mask]
                chosen_count = athlete.exercises_per_session - 1
                chosen_indices = rng.sample(
                    range(len(other_rows)), min(chosen_count, len(other_rows))
                )
                selected = pd.concat([target_row, other_rows.iloc[chosen_indices]])
            elif len(pool) >= athlete.exercises_per_session:
                selected_indices = rng.sample(
                    range(len(pool)), athlete.exercises_per_session
                )
                selected = pool.iloc[selected_indices]
            else:
                selected = pool
            exercises = []
            for item in selected.to_dict(orient="records"):
                prediction = predict_prescription(
                    athlete=athlete,
                    exercise=item,
                    week_no=week_info["week"],
                    day_no=day_no,
                )
                base_sets = prediction["sets"] if prediction else int(item["sets"])
                sets = max(1, int(math.floor(base_sets * week_info["set_multiplier"])))
                exercise = {
                    "exercise_name": item["exercise_name"],
                    "sets": sets,
                    "prescription_type": item["prescription_type"],
                    "dataset_intensity_0_10": item.get("dataset_intensity_0_10"),
                    "prescription_source": (
                        "random_forest_plus_rule_based_periodization"
                        if prediction
                        else "dataset_median_plus_rule_based_periodization"
                    ),
                }
                if item["prescription_type"] == "time":
                    duration = item.get("duration_seconds")
                    if duration is None or pd.isna(duration):
                        continue
                    exercise["duration_seconds"] = int(duration)
                else:
                    reps = prediction.get("reps") if prediction else item.get("reps")
                    if reps is None or pd.isna(reps):
                        continue
                    exercise["reps"] = int(reps)
                exercises.append(exercise)

            sessions.append({"day": day_no, "exercises": exercises})

        weeks_out.append(
            {
                "week": week_info["week"],
                "phase": week_info["phase"],
                "is_deload": week_info["is_deload"],
                "phase_note": week_info["phase_note"],
                "sessions": sessions,
            }
        )

    return {
        "candidate_id": f"candidate-{candidate_index:02d}",
        "weeks": weeks_out,
        "goal_suitability": None,
        "goal_suitability_status": "not_assessed",
        "selection_seed": seed,
    }


def generate_and_evaluate_candidates(
    request: CandidateGenerationRequest,
) -> dict[str, Any]:
    athlete = request.athlete
    catalogue, selection_note = _get_catalogue(athlete)
    schedule = _schedule_for(athlete)
    assumption = ExecutionAssumption(
        set_completion_probability=request.set_completion_probability
    )

    evaluations = []
    seen_signatures: set[tuple[str, ...]] = set()
    attempts = 0
    max_attempts = request.candidate_count * 5
    while len(evaluations) < request.candidate_count and attempts < max_attempts:
        attempts += 1
        seed = request.random_seed + attempts - 1
        candidate = _build_candidate(
            athlete, catalogue, schedule, len(evaluations) + 1, seed
        )
        signature = tuple(
            sorted(
                {
                    ex["exercise_name"]
                    for week in candidate["weeks"]
                    for session in week["sessions"]
                    for ex in session["exercises"]
                }
            )
        )
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        metrics = simulate_plan(
            candidate,
            trials=request.simulation_trials,
            assumption=assumption,
            seed=seed,
        )
        feasibility = float(metrics["probability_meeting_set_completion_target"])
        evaluations.append(
            {
                "candidate_id": candidate["candidate_id"],
                "execution_feasibility": feasibility,
                "eligible_by_feasibility": feasibility >= request.feasibility_threshold,
                "feasibility_threshold": request.feasibility_threshold,
                "goal_suitability": None,
                "goal_suitability_status": "not_assessed",
                "simulation": metrics,
                "plan": candidate,
            }
        )

    eligible = [e for e in evaluations if e["eligible_by_feasibility"]]
    eligible.sort(
        key=lambda x: (
            x["execution_feasibility"],
            x["simulation"]["expected_set_completion_rate"],
        ),
        reverse=True,
    )

    return {
        "status": "feasibility_candidates_found"
        if eligible
        else "no_candidate_met_feasibility_threshold",
        "candidate_count_requested": request.candidate_count,
        "candidate_count_generated": len(evaluations),
        "eligible_count": len(eligible),
        "selected": eligible[:2],
        "all_evaluations": evaluations,
        "selection_note": selection_note,
        "execution_assumption": {
            "set_completion_probability": request.set_completion_probability,
            "source": "configurable prototype assumption; not learned from observed athlete outcomes",
        },
        "important_limitations": [
            "Candidates are full-duration schedules, but the exercise pool is sampled from the existing filtered catalogue.",
            "Goal suitability is not yet assessed; do not interpret feasibility ranking as goal-optimal programme selection.",
            "Set outcomes are assumed independent with a common completion probability.",
            "Candidate generation does not read or write accepted programme state or adaptive feedback state.",
            "This endpoint does not save or accept a candidate programme.",
        ],
    }

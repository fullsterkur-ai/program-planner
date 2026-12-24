
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from schemas import AthleteInput


ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "programs_cleaned.parquet"
)
DATA_PATH = (
    ROOT / "data" / "raw" / "programs_detailed_boostcamp_kaggle.csv"
)

MODEL_PATH = ROOT / "models" / "prescription_model.joblib"
GYM_EXERCISE_PATH = (
    ROOT / "data" / "raw" / "gym_exercise_dataset.csv"
)

EXERCISE_PATH = (
    ROOT / "data" / "raw" / "exercise_dataset.csv"
)

_METADATA_CACHE = None
_PROGRAM_DATA_CACHE = None
ML_BUNDLE = None


GOAL_TERMS = {
    "strength": [
        "strength",
        "powerlifting",
        "powerbuilding",
        "athletics",
    ],
    "hypertrophy": [
        "bodybuilding",
        "muscle",
        "sculpting",
        "hypertrophy",
        "powerbuilding",
    ],
    "general_fitness": [
        "fitness",
        "athletics",
        "general",
        "muscle",
    ],
}

LEVEL_ALIASES = {
    "beginner": ["beginner", "novice"],
    "novice": ["novice", "beginner"],
    "intermediate": ["intermediate"],
    "advanced": ["advanced"],
}

EQUIPMENT_ALIASES = {
    "full gym": ["full gym", "gym"],
    "garage gym": ["garage gym", "garage"],
    "at home": ["at home", "home"],
    "dumbbell only": ["dumbbell only", "dumbbell"],
}


def safe_text(value: Any) -> str:
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    if isinstance(value, (list, tuple, set)):
        return " ".join(str(x) for x in value)

    value = str(value).strip()

    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, (list, tuple, set)):
                return " ".join(str(x) for x in parsed)

        except (ValueError, SyntaxError):
            pass

    return value


def normalize(value: Any) -> str:
    return re.sub(r"\s+", " ", safe_text(value).lower()).strip()

def normalize_exercise_name(value: Any) -> str:
    """Normalize exercise names for matching across datasets."""
    value = normalize(value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()   

def normalize_muscle_list(value: Any) -> Any:
    """Trim whitespace and trailing commas from muscle-list fields."""
    if not isinstance(value, str):
        return value

    return value.strip().strip(",").strip()


# Explicit programme-name -> gym-catalogue-name mappings.
# Only add aliases when the movement match is sufficiently clear.


# Exact or sufficiently equivalent programme-name -> catalogue-name mappings.
# These mappings inherit the full catalogue row, so only include
# mappings where equipment and exercise variation are compatible.

EXERCISE_METADATA_ALIASES = {
    normalize_exercise_name("Bench Press (Barbell)"):
        normalize_exercise_name("bench press"),

    normalize_exercise_name("Incline Bench Press (Barbell)"):
        normalize_exercise_name("incline bench press"),

    normalize_exercise_name("Deadlift (Barbell)"):
        normalize_exercise_name("barbell deadlift"),

    normalize_exercise_name("Bent Over Row (Barbell)"):
        normalize_exercise_name("barbell bent over row"),

    normalize_exercise_name("Barbell Row"):
        normalize_exercise_name("barbell bent over row"),

    normalize_exercise_name("Bicep Curl (Barbell)"):
        normalize_exercise_name("barbell curl"),

    normalize_exercise_name("Incline Curl (Dumbbell)"):
        normalize_exercise_name("incline curl"),

    normalize_exercise_name("Lat Pulldown"):
        normalize_exercise_name("pulldown"),

    normalize_exercise_name("Seated Row (Cable)"):
        normalize_exercise_name("seated row"),

    normalize_exercise_name("Lateral Raise (Cable)"):
        normalize_exercise_name("lateral raise"),

    normalize_exercise_name("Hack Squat"):
        normalize_exercise_name("squat hack squat"),

    normalize_exercise_name("Chest Press (Machine)"):
        normalize_exercise_name("chest press"),

    normalize_exercise_name("Pec Deck (Machine)"):
        normalize_exercise_name("flies pec deck fly"),

    normalize_exercise_name("Leg Press"):
        normalize_exercise_name("leg presses"),

    normalize_exercise_name("Leg Press (45 Degrees)"):
        normalize_exercise_name("leg presses 45 leg press"),

    normalize_exercise_name("Pull-Up (Weighted)"):
        normalize_exercise_name("pull up"),

    normalize_exercise_name("Tricep Pushdown (Cable)"):
        normalize_exercise_name("pushdown"),
}


# Partial matches inherit only the explicitly approved fields.
# Never include equipment, preparation, or execution unless their
# compatibility has been independently verified.


EXERCISE_METADATA_PARTIAL_ALIASES = {
    normalize_exercise_name("Pull-Up (Bodyweight)"): {
    "target_key": normalize_exercise_name("pull up"),
    "fields": [
        "main_muscle",
        "target_muscles",
        "secondary_muscles",
    ],
},

    normalize_exercise_name("Seated Hamstring Curl"): {
        "target_key": normalize_exercise_name("seated leg curl"),
        "fields": [
            "main_muscle",
            "target_muscles",
            "secondary_muscles",
        ],
    },

    normalize_exercise_name("Overhead Press (Barbell)"): {
        "target_key": normalize_exercise_name(
            "barbell seated overhead press"
        ),
        "fields": [
            "catalogue_target",
            "body_part",
            "catalogue_equipment",
        ],
    },

    normalize_exercise_name("Squat (Barbell)"): {
        "target_key": normalize_exercise_name("squat"),
        "fields": [
            "main_muscle",
            "target_muscles",
            "metadata_equipment",
        ],
    },

    normalize_exercise_name("Incline Bench Press (Dumbbell)"): {
        "target_key": normalize_exercise_name(
            "barbell incline bench press"
        ),
        "fields": [
            "catalogue_target",
            "body_part",
        ],
    },
    normalize_exercise_name("Lateral Raise (Dumbbell)"): {
    "target_key": normalize_exercise_name("lateral raise"),
    "fields": [
        "main_muscle",
        "target_muscles",
        "secondary_muscles",
    ],
},
}


def load_exercise_metadata() -> pd.DataFrame:
    """
    Load optional exercise catalogues and combine their metadata.

    The detailed Boostcamp dataset remains the primary source
    for sets, reps, duration and programme prescriptions.
    """
    global _METADATA_CACHE

    if _METADATA_CACHE is not None:
        return _METADATA_CACHE.copy()

    metadata_frames = []

    # Gym catalogue: target muscles, equipment and mechanics.
    if GYM_EXERCISE_PATH.exists():
        gym = pd.read_csv(GYM_EXERCISE_PATH, low_memory=False)
        gym.columns = [str(c).strip() for c in gym.columns]

        name_col = find_column(
            gym,
            ["Exercise Name", "exercise_name", "name"],
        )

        if name_col:
            rename_map = {
                "Equipment": "metadata_equipment",
                "Target_Muscles": "target_muscles",
                "Main_muscle": "main_muscle",
                "Mechanics": "mechanics",
                "Utility": "utility",
                "Force": "force",
                "Difficulty (1-5)": "difficulty",
                "Secondary Muscles": "secondary_muscles",
                "Preparation": "preparation",
                "Execution": "execution",
            }

            gym = gym.rename(columns={
                old: new
                for old, new in rename_map.items()
                if old in gym.columns
            })
            
            for column in [
                "target_muscles",
                "secondary_muscles",
                "main_muscle",
            ]:
                if column in gym.columns:
                    gym[column] = gym[column].map(normalize_muscle_list)


            gym["exercise_key"] = gym[name_col].map(
                normalize_exercise_name
            )

            columns = [
                "exercise_key",
                "metadata_equipment",
                "target_muscles",
                "main_muscle",
                "mechanics",
                "utility",
                "force",
                "difficulty",
                "secondary_muscles",
                "preparation",
                "execution",
            ]

            gym = gym[
                [c for c in columns if c in gym.columns]
            ].copy()

            gym = gym[
                gym["exercise_key"].ne("")
            ].drop_duplicates("exercise_key")

            metadata_frames.append(gym)

    # Smaller catalogue: body part and equipment mapping.
    if EXERCISE_PATH.exists():
        exercises = pd.read_csv(
            EXERCISE_PATH,
            low_memory=False,
        )
        exercises.columns = [
            str(c).strip() for c in exercises.columns
        ]

        name_col = find_column(
            exercises,
            ["name", "exercise_name", "Exercise Name"],
        )
        target_col = find_column(exercises, ["target"])
        body_part_col = find_column(
            exercises,
            ["bodyPart", "body_part"],
        )
        equipment_col = find_column(
            exercises,
            ["equipment"],
        )

        if name_col:
            small = pd.DataFrame({
                "exercise_key": exercises[name_col].map(
                    normalize_exercise_name
                )
            })

            if target_col:
                small["catalogue_target"] = exercises[target_col]

            if body_part_col:
                small["body_part"] = exercises[body_part_col]

            if equipment_col:
                small["catalogue_equipment"] = (
                    exercises[equipment_col]
                )

            small = small[
                small["exercise_key"].ne("")
            ].drop_duplicates("exercise_key")

            metadata_frames.append(small)

    if not metadata_frames:
        _METADATA_CACHE = pd.DataFrame(
            columns=["exercise_key"]
        )
        return _METADATA_CACHE.copy()

    metadata = metadata_frames[0]

    for other in metadata_frames[1:]:
        metadata = metadata.merge(
            other,
            on="exercise_key",
            how="outer",
        )

    _METADATA_CACHE = metadata
    return metadata.copy()

def find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    return next(
        (
            lookup[c.lower()]
            for c in candidates
            if c.lower() in lookup
        ),
        None,
    )


def load_dataset() -> pd.DataFrame:

    global _PROGRAM_DATA_CACHE

    if _PROGRAM_DATA_CACHE is not None:
        return _PROGRAM_DATA_CACHE

    if not PROCESSED_DATA_PATH.exists():

        raise FileNotFoundError(
            "Processed dataset not found at "
            f"{PROCESSED_DATA_PATH}. "
            "Run preprocess_dataset.py first."
        )

    print("Loading processed dataset...")

    df = pd.read_parquet(
        PROCESSED_DATA_PATH,
        engine="pyarrow",
    )

    required = [
        "exercise_name",
        "sets",
        "reps",
        "duration_seconds",
        "rep_count",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Processed dataset is missing "
            f"required columns: {missing}"
        )

    _PROGRAM_DATA_CACHE = df

    print(
        f"Processed dataset loaded: "
        f"{len(df):,} rows"
    )

    return _PROGRAM_DATA_CACHE


def list_match(value: Any, terms: list[str]) -> bool:
    value_norm = normalize(value)
    return any(term in value_norm for term in terms)


def candidate_rows(
    df: pd.DataFrame,
    athlete: AthleteInput,
) -> pd.DataFrame:
    candidates = df.copy()

    goal_col = find_column(candidates, ["goal", "goals"])

    level_col = find_column(
        candidates,
        ["level", "experience", "experience_level"],
    )

    equipment_col = find_column(
        candidates,
        ["equipment", "equipment_type"],
    )

    if goal_col:
        terms = GOAL_TERMS.get(
            normalize(athlete.goal),
            [normalize(athlete.goal)],
        )

        mask = candidates[goal_col].map(
            lambda x: list_match(x, terms)
        )

        if mask.any():
            candidates = candidates[mask].copy()

    if level_col:
        terms = LEVEL_ALIASES.get(
            normalize(athlete.experience),
            [normalize(athlete.experience)],
        )

        mask = candidates[level_col].map(
            lambda x: list_match(x, terms)
        )

        if mask.any():
            candidates = candidates[mask].copy()

    if equipment_col:
        requested = normalize(athlete.equipment)

        def canonical_equipment(value: Any) -> str:
            value = normalize(value)

            if "dumbbell" in value:
                return "dumbbell only"

            if "garage" in value:
                return "garage gym"

            if "home" in value:
                return "at home"

            if "full gym" in value or value == "gym":
                return "full gym"

            return value

        requested_canonical = canonical_equipment(requested)

        equipment_values = candidates[equipment_col].map(
            canonical_equipment
        )

        mask = equipment_values.eq(requested_canonical)

        # Avoid an empty result when the dataset uses other labels.
        # In that case, retain the candidates and report the limitation.
        if mask.any():
            candidates = candidates[mask].copy()

    return candidates

def summarize_exercises(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for name, group in candidates.groupby(
        "exercise_name",
        dropna=True,
    ):
        set_values = pd.to_numeric(
            group["sets"],
            errors="coerce",
        )
        set_values = set_values[set_values.between(1, 10)]

        rep_values = pd.to_numeric(
            group["rep_count"],
            errors="coerce",
        )
        rep_values = rep_values[rep_values.between(1, 50)]

        duration_values = pd.to_numeric(
            group["duration_seconds"],
            errors="coerce",
        )
        duration_values = duration_values[
            duration_values.between(1, 3600)
        ]

        if "intensity" in group.columns:
            intensity_values = pd.to_numeric(
                group["intensity"],
                errors="coerce",
            )
        else:
            intensity_values = pd.Series(dtype=float)

        if not rep_values.empty:
            prescription_type = "reps"
            target_reps = int(
                round(float(rep_values.median()))
            )
            duration_seconds = None

        elif not duration_values.empty:
            prescription_type = "time"
            target_reps = None
            duration_seconds = int(
                round(float(duration_values.median()))
            )

        else:
            continue

        rows.append({
            "exercise_name": str(name),
            "exercise_key": normalize_exercise_name(name),
            "sets": (
                int(round(float(set_values.median())))
                if not set_values.empty
                else 3
            ),
            "prescription_type": prescription_type,
            "reps": target_reps,
            "duration_seconds": duration_seconds,
            "dataset_intensity_0_10": (
                round(float(intensity_values.median()), 1)
                if not intensity_values.dropna().empty
                else None
            ),
            "record_count": int(len(group)),
        })

    # Build the DataFrame after collecting every exercise.
    result = pd.DataFrame(rows)

    if result.empty:
        return result

    
    metadata = load_exercise_metadata()

    if not metadata.empty:
        # Keep track of how each exercise was matched.
        exact_aliases = EXERCISE_METADATA_ALIASES
        partial_aliases = EXERCISE_METADATA_PARTIAL_ALIASES

        source_keys = result["exercise_key"]

        result["metadata_key"] = source_keys.copy()
        result["metadata_match_type"] = "unmatched"

        catalogue_keys = set(metadata["exercise_key"].dropna())

        # Direct name matches have priority unless an explicit alias
        # overrides the source key.
        direct_match = source_keys.isin(catalogue_keys)

        result.loc[direct_match, "metadata_match_type"] = "exact_name"

        # Apply full-row aliases.
        for source_key, target_key in exact_aliases.items():
            mask = source_keys.eq(source_key)

            result.loc[mask, "metadata_key"] = target_key
            result.loc[mask, "metadata_match_type"] = "approved_alias"

        # Apply partial aliases and remember which fields are allowed.
        partial_field_rules = {}

        for source_key, rule in partial_aliases.items():
            mask = source_keys.eq(source_key)
            target_key = rule["target_key"]

            result.loc[mask, "metadata_key"] = target_key
            result.loc[mask, "metadata_match_type"] = "partial_alias"

            partial_field_rules[source_key] = set(rule["fields"])

        metadata = metadata.rename(
            columns={"exercise_key": "metadata_key"}
        )

        result = result.merge(
            metadata,
            on="metadata_key",
            how="left",
            validate="many_to_one",
        )

        # An alias is not a successful match if its target is absent.
        valid_target = result["metadata_key"].isin(
            set(metadata["metadata_key"].dropna())
        )

        result.loc[~valid_target, "metadata_match_type"] = "unmatched"

        # Partial aliases must not inherit unapproved fields.
        metadata_fields = [
            column
            for column in metadata.columns
            if column != "metadata_key"
        ]

        partial_mask = result["metadata_match_type"].eq("partial_alias")

        for source_key, allowed_fields in partial_field_rules.items():
            source_mask = partial_mask & result["exercise_key"].eq(
                source_key
            )

            for column in metadata_fields:
                if column not in allowed_fields:
                    result.loc[source_mask, column] = pd.NA

    result = result.sort_values(
        ["record_count", "exercise_name"],
        ascending=[False, True],
    )

    return result.reset_index(drop=True)

def normalize_ml_goal(goal: str) -> str:
    value = normalize(goal)

    if any(
        x in value
        for x in [
            "strength",
            "powerlifting",
            "powerbuilding",
            "athletics",
        ]
    ):
        return "strength"

    if any(
        x in value
        for x in [
            "hypertrophy",
            "bodybuilding",
            "muscle",
            "sculpting",
        ]
    ):
        return "hypertrophy"

    return "general_fitness"


def normalize_ml_experience(experience: str) -> str:
    value = normalize(experience)

    if value in ("beginner", "novice"):
        return "beginner"

    if value == "intermediate":
        return "intermediate"

    if value == "advanced":
        return "advanced"

    return "unknown"


def normalize_ml_equipment(equipment: str) -> str:
    value = normalize(equipment)

    if "dumbbell" in value:
        return "dumbbell only"

    if "garage" in value:
        return "garage gym"

    if "home" in value:
        return "at home"

    if "gym" in value:
        return "full gym"

    return "unknown"


def load_ml_bundle():
    global ML_BUNDLE

    if ML_BUNDLE is None and MODEL_PATH.exists():
        ML_BUNDLE = joblib.load(MODEL_PATH)

    return ML_BUNDLE


def predict_prescription(
    athlete: AthleteInput,
    exercise: dict,
    week_no: int,
    day_no: int,
):
    bundle = load_ml_bundle()

    # Keep the existing fallback if no model bundle is available.
    if bundle is None:
        return None

    features = pd.DataFrame([{
        "goal": normalize_ml_goal(athlete.goal),
        "experience": normalize_ml_experience(athlete.experience),
        "equipment": normalize_ml_equipment(athlete.equipment),
        "exercise_name": exercise["exercise_name"],
        "program_length": athlete.weeks,
        "time_per_workout": np.nan,
        "week": week_no,
        "day": day_no,
    }])

    predicted_sets = bundle["sets_model"].predict(features)[0]

    predicted_sets = int(
        np.clip(round(float(predicted_sets)), 1, 10)
    )

    predicted_reps = None

    if exercise["prescription_type"] == "reps":
        predicted_reps = bundle["reps_model"].predict(features)[0]

        predicted_reps = int(
            np.clip(round(float(predicted_reps)), 1, 50)
        )

    return {
        "sets": predicted_sets,
        "reps": predicted_reps,
        "model_used": True,
    }

# Program Planner

> Periodized program planner and recommendation generator for Fullsterkur.ai.

<br />
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#tech-stack">Tech Stack</a></li>
    <li><a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#running-the-service">Running the Service</a></li>
        <li><a href="#Programme workflow">Programme workflow</a></li>
      </ul>
    </li>
    <li><a href="#project-structure">Project Structure</a></li>
  </ol>
</details>

---

## Tech Stack

| <img src="https://raw.githubusercontent.com/github/explore/main/topics/python/python.png" width="60" /> | <img src="https://raw.githubusercontent.com/github/explore/main/topics/scikit-learn/scikit-learn.png" width="60" /> | <img src="https://raw.githubusercontent.com/github/explore/main/topics/pandas/pandas.png" width="60" /> | <img src="https://raw.githubusercontent.com/github/explore/main/topics/fastapi/fastapi.png" width="60" /> |
| :-----------------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------: |
|                   **Python**<br>Language the service and model pipeline are built in.                   |                     **scikit-learn**<br>Trains the models behind periodization recommendations.                     |           **pandas / NumPy**<br>Data loading, cleaning, and feature preparation for training.           |          **FastAPI**<br>Serves the trained model and planning logic to the Mobile app over HTTP.          |

---

## Getting Started

### Prerequisites

- [Python](https://www.python.org/downloads/)

### Installation

1. Clone the repo
   ```bash
   git clone https://github.com/fullsterkur-ai/program-planner.git
   cd program-planner
   ```
2. Create and activate a virtual environment
   ```bash
   python -m venv .venv
   ```
   Windows:
   ```bash
   .venv\Scripts\activate
   ```
   macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```
3. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables
   ```bash
   cp .env.example .env
   # set the relevant environment variables
   ```

### Rebuiling local model/data (only if needed)

The included `programs_cleaned.parquet` and `prescription_model.joblib` are ready-to-use runtime artifacts. If they are missing or you intentionally want to regenerate them, please follow these steps.

1. Download the datasets from this [drive link](https://drive.google.com/drive/folders/1Kj3ns0JAfZyCvjxeaVG5Xk3HgILy51nf?usp=sharing), extract, and place them in `data` folder.

2. Run the following commands

```bash
python src/ml/preprocess_dataset.py
python src/ml/train_model.py
```

3. Verify that there are artifacts generated inside `models` directory

---

### Running the Service

```
uvicorn src.main:app --reload --port [PORT_NUMBER]
```

---

## Project Structure

```
program-planner/   # Trained models and training outputs
├── data/        # Datasets
├── models/          # Model training code
└── requirements.txt
```

---

## Programme workflow

1. `POST /generate-candidates` generates and evaluates full-duration candidate schedules. It does not save them.
2. The user selects a candidate and sends its `plan` object with their `athlete_id` to `POST /accept-plan`.
3. The accepted schedule is stored in `training_programs`; the active week and its prescriptions are stored in `athlete_program_states`.
4. `POST /workout-feedback` validates the workout against the accepted prescription and stores history in `workout_feedback`.
5. `POST /complete-week` checks that all planned exercises have feedback (unless explicitly closed as incomplete), updates programme progress, and advances the current week.
6. `GET /accepted-program/{athlete_id}`, `GET /programme-progress/{athlete_id}`, and `GET /training-history/{athlete_id}` retrieve saved information.

`POST /generate-plan` remains available for generating a single requested week. A full programme must be generated through `/generate-candidates` before using `/accept-plan`.

--

## See Also

- [Main repository README](https://github.com/fullsterkur-ai/J26-SE-342): project overview, architecture, components, and team
- [DEVELOPMENT.md](https://github.com/fullsterkur-ai/J26-SE-342/blob/main/DEVELOPMENT.md): coding conventions and branching/merging strategy

<p align="right">(<a href="#program-planner">back to top</a>)</p>

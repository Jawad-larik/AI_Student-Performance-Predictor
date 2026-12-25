# Student Success Analytics & Early Warning System

An educational analytics and point-in-time machine learning research prototype that evaluates whether first-four-week learning engagement can identify learners who may benefit from voluntary academic support. Built with Python, pandas, scikit-learn and Streamlit.

**Research prototype only.** Individual examples are synthetic; the historical dataset is not a live student monitoring system. Do not use this project for grading, admissions, discipline or automated decisions.

## What it does

- Explore historical aggregate enrollment outcomes and engagement by course presentation.
- Evaluate failure or withdrawal after the start of day 28 using only data available through day 27.
- Compare calibrated classifiers against simple baselines and inspect precision, recall, calibration and subgroup results.
- Explore synthetic student engagement; individual estimates require a compatible locally trained model with a passed offline gate.
- Calculate existing grade categories deterministically, preserving the original project's core functionality.

## Verified holdout results

Open University Learning Analytics Dataset (OULAD), historical 2014J holdout. Student IDs are purged across final partitions. The candidate was selected on earlier cohorts; calibration and threshold selected on distinct 2014B students.

| Metric | Result |
|---|---:|
| Eligible enrollments across presentations | 27,434 |
| Holdout enrollments | 9,126 |
| Holdout event prevalence / constant baseline AP | 0.4023 |
| Low week-four engagement baseline AP | 0.5315 |
| Selected calibrated logistic regression AP | 0.5713 |
| ROC-AUC | 0.6663 |
| Brier score | 0.2246 |
| Precision at frozen threshold | 0.6582 |
| Recall at frozen threshold | 0.2193 |
| Alert fraction | 13.40% |

Paired student-grouped bootstrap 95% interval for AP difference versus stronger baseline: [0.0288, 0.0512] (1,000 valid replicates). Offline numerical gate passed. Recall is low: 2,866 of 3,671 holdout events were not flagged, so it cannot replace ordinary student support. No real-world deployment or causal intervention effectiveness has been validated. See [model card](docs/model-card.md) and [full aggregate evaluation](reports/evaluation.json).

## Local setup (Windows PowerShell)

```powershell
git clone https://github.com/Jawad-larik/AI_Student-Performance-Predictor.git
Set-Location AI_Student-Performance-Predictor
git switch modernization/student-success   # while review branch is pending
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m streamlit run Home.py
```

The app works without downloading OULAD or loading a model. From the repository root, after following [data instructions](data/README.md), optionally reproduce the study:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe scripts/train_model.py
.\.venv\Scripts\python.exe scripts/evaluate_model.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src scripts tests pages Home.py
.\.venv\Scripts\python.exe -m pip_audit -r requirements.txt -r requirements-dev.txt
```

The TOML experiment configuration fixes the cutoff, seed and simulated capacity. Do not repeatedly tune using the 2014J holdout. Generated models and record-level datasets stay local and ignored.

## Architecture and repository
```text
Official OULAD -> schema/checksum -> eligible cohort -> point-in-time features
  -> historical splits -> candidate selection -> calibration -> threshold
  -> untouched holdout evaluation -> local model and aggregate evidence
  -> Streamlit analytics / synthetic warning / model evidence / grade explorer
```
- `src/student_success/`: reusable data, feature, split, training, evaluation and inference modules.
- `scripts/`: prepare, train and evaluate entry points.
- `pages/`: Streamlit pages; `Home.py` is entry point.
- `data/fixtures/`: hand-authored synthetic test fixtures.
- `reports/`: aggregate evidence only; `models/`: local artifact contract.
- `tests/`: point-in-time, model and UI smoke tests; GitHub Actions runs lint, tests and dependency audit.

See [architecture](docs/architecture.md), [data card](docs/data-card.md) and [design decision](docs/adr/0001-point-in-time-risk.md).

## Original project and academic integrity

The original project categorized performance using the same examination scores that defined its label. Its 96.5% retrospective classification accuracy was affected by target leakage and is not evidence of future prediction. See [legacy audit](docs/legacy-audit.md). The original notebook, CSV, binary pipeline, style file and old dependency manifest remain in Git history and the repository, but are not used by the modernized inference path. Do not load the old pickle/joblib from untrusted sources.

## Attribution

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171. Dataset from [UCI](https://doi.org/10.24432/C5KK69), listed under CC BY 4.0. Derived aggregate reports are computed from the source; synthetic examples are not real student records. No source-code license is being added in this modernization.

**Muhammad Jawad Larik** · [Portfolio](https://jawadlarik.vercel.app/) · [GitHub](https://github.com/Jawad-larik)

**Security review:** The dependency audit reports an unresolved Pillow advisory with no listed fixed version. See [security review](docs/security-review.md). This review branch is not production-ready.

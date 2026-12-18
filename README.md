# Student Performance Predictor (web app + trained ML model)

1. Install Python 3.10+
2. `pip install -r requirements.txt`
3. `python app.py`  then open http://localhost:5000

## How it works
- `train.py` trains two scikit-learn models on `data/student-por.csv` (UCI Student Performance, 649 students) and saves them to `model/` (joblib):
  linear regression (predicts final grade G3) and logistic regression (chance G3 < 10).
  One pair uses G1 only, the other uses G1 and G2. Run `python train.py` to retrain.
- `app.py` (Flask) loads the saved models. `POST /api/predict` takes the form values and returns the grade, risk, priority, main factors and support actions.
- `static/index.html` is the interface: enter data -> model processes it -> prediction is displayed.

## Use your own dataset
Replace the file in `data/` (same column names) or edit DATA/NUM/CAT at the top of `train.py`, then run `python train.py`.

## Notes
Sex and school are not used as inputs (fairness). Use for support only, never for grading or admissions.

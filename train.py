"""Train the Student Performance models and save them to model/.
Run once:  python train.py      (app.py also runs it automatically if model/ is empty)
"""
import json, os
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, recall_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = os.path.join("data", "student-por.csv")
NUM = ["age", "Medu", "studytime", "failures", "goout", "absences"]
CAT = ["higher", "internet"]   # sex and school are deliberately NOT used (fairness)
STAGES = {"early": ["G1"], "mid": ["G1", "G2"]}   # which grades are known
PASS = 10

def make_pipe(model, num):
    pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("model", model)])

def main():
    df = pd.read_csv(DATA, sep=None, engine="python")
    df["at_risk"] = (df["G3"] < PASS).astype(int)
    os.makedirs("model", exist_ok=True)
    metrics, ranges = {}, {c: [float(df[c].min()), float(df[c].max())] for c in NUM + ["G1", "G2"]}
    for stage, grades in STAGES.items():
        num = NUM + grades
        X = df[num + CAT]
        Xtr, Xte, ytr, yte, rtr, rte = train_test_split(X, df["G3"], df["at_risk"], test_size=0.2, random_state=42, stratify=df["at_risk"])
        reg = make_pipe(LinearRegression(), num).fit(Xtr, ytr)
        clf = make_pipe(LogisticRegression(C=1.0, max_iter=5000), num).fit(Xtr, rtr)
        pg, pr = np.clip(reg.predict(Xte), 0, 20), clf.predict_proba(Xte)[:, 1]
        flag = pr >= 0.20
        metrics[stage] = {"mae": round(mean_absolute_error(yte, pg), 2), "r2": round(r2_score(yte, pg), 2),
                          "auc": round(roc_auc_score(rte, pr), 2),
                          "recall": round(recall_score(rte, flag), 2), "precision": round(precision_score(rte, flag), 2),
                          "test_students": int(len(yte))}
        # final models use ALL students
        reg.fit(X, df["G3"]); clf.fit(X, df["at_risk"])
        joblib.dump({"reg": reg, "clf": clf, "features": num + CAT, "num": num,
                     "train_mean": clf.named_steps["pre"].transform(X).mean(axis=0)}, f"model/{stage}.joblib")
    json.dump({"metrics": metrics, "ranges": ranges, "rows": int(len(df)), "failed": int(df["at_risk"].sum())}, open("model/meta.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

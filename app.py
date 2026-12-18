"""Student Performance Predictor - web app (Flask + scikit-learn).
Run:  pip install -r requirements.txt  ->  python app.py  ->  open http://localhost:5000
"""
import json, os
import joblib, numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if not os.path.exists("model/meta.json"):
    import train; train.main()

META = json.load(open("model/meta.json"))
MODELS = {s: joblib.load(f"model/{s}.joblib") for s in ("early", "mid")}
HIGH, MED = 0.50, 0.20
LABELS = {"age": "Age", "Medu": "Mother's education", "studytime": "Weekly study time", "failures": "Past class failures",
          "goout": "Going out with friends", "absences": "Absences", "G1": "First-period grade (G1)", "G2": "Second-period grade (G2)",
          "higher": "Wants higher education", "internet": "Internet at home"}
ACTIONS = {
    "High": ["Personal meeting with the student within one week", "Tutoring or mentoring plan", "Contact the family and check attendance"],
    "Medium": ["Small-group revision sessions", "Monitor attendance and the next assessment"],
    "Low": ["Routine monitoring", "Offer enrichment or a peer-tutor role"],
}
INT = {"age": (14, 22), "Medu": (0, 4), "studytime": (1, 4), "failures": (0, 4), "goout": (1, 5), "absences": (0, 93), "G1": (0, 20), "G2": (0, 20)}
CHOICES = {"higher": ["yes", "no"], "internet": ["yes", "no"]}

app = Flask(__name__, static_folder="static", static_url_path="")


def explain(bundle, row):
    """Contribution of each input to the failing-risk score (log-odds), relative to an average student."""
    pre, lr = bundle["clf"].named_steps["pre"], bundle["clf"].named_steps["model"]
    z = pre.transform(row)[0]
    contrib = lr.coef_[0] * (z - bundle["train_mean"])
    names = list(pre.get_feature_names_out())
    out = {}
    for n, c in zip(names, contrib):
        base = n.split("__", 1)[1]
        key = next((k for k in LABELS if base == k or base.startswith(k + "_")), base)
        out[key] = out.get(key, 0.0) + float(c)
    items = sorted(out.items(), key=lambda kv: -abs(kv[1]))[:6]
    return [{"feature": k, "label": LABELS.get(k, k), "effect": round(v, 3)} for k, v in items if abs(v) > 0.05]


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/meta")
def meta():
    return jsonify(META)


@app.post("/api/predict")
def predict():
    d = request.get_json(silent=True) or {}
    stage = "mid" if d.get("g2") not in (None, "") else "early"
    bundle = MODELS[stage]
    row, clean = {}, {}
    try:
        for k, (lo, hi) in INT.items():
            if k == "G2" and stage == "early":
                continue
            v = d.get(k.lower() if k in ("G1", "G2") else k)
            v = float(v)
            if not lo <= v <= hi:
                return jsonify({"ok": False, "error": f"{LABELS[k]} must be between {lo} and {hi}."}), 400
            row[k] = v
        for k, opts in CHOICES.items():
            if d.get(k) not in opts:
                return jsonify({"ok": False, "error": f"{LABELS[k]} must be one of {opts}."}), 400
            row[k] = d[k]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Please fill in every field with a number."}), 400
    X = pd.DataFrame([row])[bundle["features"]]
    grade = float(np.clip(bundle["reg"].predict(X)[0], 0, 20))
    risk = float(bundle["clf"].predict_proba(X)[0, 1])
    tier = "High" if risk >= HIGH else "Medium" if risk >= MED else "Low"
    return jsonify({"ok": True, "stage": stage, "grade": round(grade, 1), "grade_low": round(max(0, grade - META["metrics"][stage]["mae"]), 1),
                    "grade_high": round(min(20, grade + META["metrics"][stage]["mae"]), 1), "risk": round(risk, 3), "tier": tier,
                    "will_pass": grade >= 10, "actions": ACTIONS[tier], "drivers": explain(bundle, X),
                    "metrics": META["metrics"][stage]})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)

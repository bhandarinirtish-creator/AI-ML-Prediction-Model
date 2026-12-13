"""General prediction engine for any CSV with a date column and an outcome column.

Train:   python predictor.py train data.csv --target result --date date
Predict: python predictor.py predict new.csv --min-confidence 0.7
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODELS = {
    "logistic": LogisticRegression(max_iter=2000),
    "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=42),
    "boosting": HistGradientBoostingClassifier(learning_rate=0.03, max_depth=3, random_state=42),
}


def build(model, X):
    """Clean the data, then run a calibrated model (so '70% sure' means about 70%)."""
    numbers = X.select_dtypes("number").columns.tolist()
    words = [c for c in X.columns if c not in numbers]
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer()), ("scale", StandardScaler())]), numbers),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), words),
    ])
    pipe = Pipeline([("prep", prep), ("model", model)])
    return CalibratedClassifierCV(pipe, cv=TimeSeriesSplit(3))


def train(path, target, date, out):
    df = pd.read_csv(path).dropna(subset=[target])
    df[date] = pd.to_datetime(df[date])
    df = df.sort_values(date).reset_index(drop=True)
    if len(df) < 200:
        raise SystemExit("Need at least 200 finished rows (thousands is much better).")

    X, y = df.drop(columns=[target, date]), df[target].astype(str)
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)   # past -> choose -> final exam

    scores = {}
    for name, model in MODELS.items():
        m = build(model, X).fit(X[:a], y[:a])
        scores[name] = log_loss(y[a:b], m.predict_proba(X[a:b]), labels=m.classes_)
    best = min(scores, key=scores.get)

    final = build(MODELS[best], X).fit(X[:b], y[:b])
    proba = final.predict_proba(X[b:])
    guess = final.classes_[proba.argmax(axis=1)]
    sure = proba.max(axis=1)
    lazy = DummyClassifier(strategy="most_frequent").fit(X[:b], y[:b])

    print(f"Best model: {best}")
    print(f"Always-guess-the-commonest accuracy: {accuracy_score(y[b:], lazy.predict(X[b:])):.1%}")
    print(f"Model accuracy on unseen data:       {accuracy_score(y[b:], guess):.1%}")
    print("\nMin confidence | predictions kept | accuracy")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        keep = sure >= t
        acc = f"{(guess[keep] == y[b:].values[keep]).mean():.1%}" if keep.any() else "-"
        print(f"{t:>14.0%} | {keep.mean():>16.1%} | {acc} ({keep.sum()} rows)")

    # The report above is the honest score; the saved model learns from everything.
    joblib.dump({"model": build(MODELS[best], X).fit(X, y), "columns": list(X.columns),
                 "target": target, "date": date}, out)
    print(f"\nSaved to {out}")


def predict(path, model_file, min_conf):
    saved = joblib.load(model_file)          # only load model files you made yourself
    df = pd.read_csv(path)
    if saved["target"] in df:
        df = df[df[saved["target"]].isna()]  # only rows that have no result yet
    if df.empty:
        raise SystemExit("No unfinished rows to predict.")
    proba = saved["model"].predict_proba(df[saved["columns"]])
    out = df.copy()
    out["prediction"] = saved["model"].classes_[np.argmax(proba, axis=1)]
    out["confidence"] = proba.max(axis=1).round(3)
    out.loc[out["confidence"] < min_conf, "prediction"] = "SKIP"
    out.to_csv("predictions.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "predict"])
    p.add_argument("csv")
    p.add_argument("--target", default="result")
    p.add_argument("--date", default="date")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--min-confidence", type=float, default=0.6)
    args = p.parse_args()
    if args.command == "train":
        train(args.csv, args.target, args.date, args.model)
    else:
        predict(args.csv, args.model, args.min_confidence)

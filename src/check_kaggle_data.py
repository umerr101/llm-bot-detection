"""
check_kaggle_data.py - Is the Kaggle "bot_detection_data.csv" (used by DeepBot) real or synthetic,
and do its labels carry any signal?

Usage (from the repo root):
    python src/check_kaggle_data.py
    python src/check_kaggle_data.py --path data/raw/bot_detection_data.csv

If every model scores close to 0.50 (accuracy / macro-F1 / AUC), the labels are
essentially random and a 92% accuracy on this data is not plausible.
Results are also saved to results/kaggle_check.txt.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCORING = ["accuracy", "f1_macro", "roc_auc"]


def report(name, model, X, y, cv, lines):
    s = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    line = (f"{name:<34} acc={s['test_accuracy'].mean():.3f}±{s['test_accuracy'].std():.3f}  "
            f"macroF1={s['test_f1_macro'].mean():.3f}  AUC={s['test_roc_auc'].mean():.3f}")
    print(line)
    lines.append(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/raw/bot_detection_data.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.path)
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(str(msg))

    log(f"Rows: {len(df)}   Columns: {list(df.columns)}")
    log(f"Label counts:\n{df['Bot Label'].value_counts().to_string()}")
    log(f"Unique User IDs: {df['User ID'].nunique()}   Unique usernames: {df['Username'].nunique()}")
    log(f"Unique tweets: {df['Tweet'].nunique()}   Unique locations: {df['Location'].nunique()}")
    log("\nRandom sample:")
    log(df.sample(8, random_state=0)[["Username", "Tweet", "Location", "Bot Label"]].to_string())

    # Signs of generated data: does any single feature differ between bots and humans?
    log("\nMean of numeric features by label (near-identical means suggest random labels):")
    num = ["Retweet Count", "Mention Count", "Follower Count"]
    log(df.groupby("Bot Label")[num].mean().round(2).to_string())
    log("\nShare verified by label:")
    log(df.groupby("Bot Label")["Verified"].apply(lambda s: s.astype(str).str.lower().eq("true").mean()).round(3).to_string())

    y = df["Bot Label"].astype(int).values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    X_meta = df[num].copy()
    X_meta["Verified"] = df["Verified"].astype(str).str.lower().eq("true").astype(int)
    X_meta["n_hashtags"] = df["Hashtags"].fillna("").astype(str).str.split().str.len()
    X_meta["tweet_len"] = df["Tweet"].fillna("").astype(str).str.len()
    created = pd.to_datetime(df["Created At"], errors="coerce")
    X_meta["created_year"] = created.dt.year.fillna(0)
    X_meta["created_hour"] = created.dt.hour.fillna(0)

    log("\n5-fold cross-validation (0.50 = chance):")
    report("Majority class (baseline)", make_pipeline(StandardScaler(), LogisticRegression(C=1e-9)),
           X_meta, y, cv, lines)
    report("Metadata - Random Forest", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
           X_meta, y, cv, lines)
    report("Metadata - Logistic Regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
           X_meta, y, cv, lines)
    report("Tweet text - TF-IDF + LogReg",
           make_pipeline(TfidfVectorizer(max_features=30000, ngram_range=(1, 2)), LogisticRegression(max_iter=2000)),
           df["Tweet"].fillna("").astype(str), y, cv, lines)
    report("Hashtags - TF-IDF + LogReg",
           make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=2000)),
           df["Hashtags"].fillna("none").astype(str), y, cv, lines)

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "kaggle_check.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved to {out / 'kaggle_check.txt'}")


if __name__ == "__main__":
    main()

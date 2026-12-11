"""
baseline_xgb.py - Metadata-only XGBoost baseline (Botometer-style profile features).

Runs, for 3 seeds:
  * within-dataset: train on A/train, test on A/test           (A = B)
  * cross-dataset:  train on A/train, test on B/test           (A != B)
    accounts of B that also exist anywhere in A are removed from B's test set,
    so no account is ever seen in training and testing. A pair whose test set is left
    with a single class is reported as not evaluable (NaN), never as a score.

Usage (from the repo root, after prepare_data.py):
    pip install xgboost
    python src/baseline_xgb.py
    python src/baseline_xgb.py --datasets cresci2015 cresci2017 twibot20 kaggle_deepbot

Outputs:
    results/runs.csv                  one row per (train, test, seed), appended
    results/xgb_matrix_macro_f1.csv   train x test matrix, mean macro-F1 over seeds
    results/xgb_matrix_mcc.csv        same for MCC
    results/xgb_importance.csv        top features per training dataset
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from xgboost import XGBClassifier

SEEDS = [42, 43, 44]

# Approximate year each dataset was collected; account age is measured up to this point,
# so "age" means the same thing in every dataset (otherwise older datasets look "younger").
COLLECTION_YEAR = {"cresci2015": 2015.0, "cresci2017": 2017.0, "twibot20": 2020.0, "kaggle_deepbot": 2023.0}

FEATURES = [
    "statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count",
    "log_followers", "log_friends", "log_statuses", "follower_friend_ratio",
    "account_age_years", "statuses_per_day", "favourites_per_day",
    "default_profile", "default_profile_image", "geo_enabled", "verified", "protected",
    "description_len", "screen_name_len", "screen_name_digits", "name_len",
    "has_url", "has_location",
]


def build_features(users: pd.DataFrame, dataset: str) -> pd.DataFrame:
    u = users.copy()
    X = pd.DataFrame(index=u.index)
    for c in ["statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count"]:
        X[c] = pd.to_numeric(u[c], errors="coerce").fillna(0)
    X["log_followers"] = np.log1p(X["followers_count"])
    X["log_friends"] = np.log1p(X["friends_count"])
    X["log_statuses"] = np.log1p(X["statuses_count"])
    X["follower_friend_ratio"] = X["followers_count"] / (X["friends_count"] + 1)

    created = pd.to_datetime(u["created_at"].astype(str).str.strip(),
                             format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    missing = created.isna()
    if missing.any():  # other date formats
        created[missing] = pd.to_datetime(u.loc[missing, "created_at"], errors="coerce", utc=True)
    year = created.dt.year + created.dt.dayofyear / 365.25
    age = (COLLECTION_YEAR.get(dataset, 2020.0) - year).clip(lower=1 / 365.25)
    X["account_age_years"] = age.fillna(age.median() if age.notna().any() else 1.0)
    X["statuses_per_day"] = X["statuses_count"] / (X["account_age_years"] * 365.25)
    X["favourites_per_day"] = X["favourites_count"] / (X["account_age_years"] * 365.25)

    for c in ["default_profile", "default_profile_image", "geo_enabled", "verified", "protected"]:
        X[c] = pd.to_numeric(u[c], errors="coerce").fillna(0)

    def s(col):
        return u[col].fillna("").astype(str).str.strip() if col in u else pd.Series("", index=u.index)

    X["description_len"] = s("description").str.len()
    X["screen_name_len"] = s("screen_name").str.len()
    X["screen_name_digits"] = s("screen_name").str.count(r"\d")
    X["name_len"] = s("name").str.len()
    X["has_url"] = (s("url") != "").astype(int)
    X["has_location"] = (s("location") != "").astype(int)
    return X[FEATURES].astype(float)


def load(processed: Path, name: str):
    users = pd.read_csv(processed / f"users_{name}.csv", dtype={"user_id": str}, low_memory=False)
    users = users.drop_duplicates("user_id").set_index("user_id")
    X = build_features(users, name)
    X.index = users.index
    y = users["label"].astype(int)
    overlap = users.get("in_other_dataset", pd.Series(0, index=users.index)).astype(int)
    splits = {seed: pd.read_csv(processed / "splits" / f"{name}_seed{seed}.csv", dtype={"user_id": str})
              for seed in SEEDS}
    return X, y, overlap, splits


def ids_for(split_df: pd.DataFrame, part: str, index: pd.Index) -> pd.Index:
    ids = split_df.loc[split_df["split"] == part, "user_id"]
    return index.intersection(ids)


def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "mcc": matthews_corrcoef(y_true, pred),
        "precision_bot": precision_score(y_true, pred, zero_division=0),
        "recall_bot": recall_score(y_true, pred, zero_division=0),
        "auc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "accuracy": accuracy_score(y_true, pred),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", default=["cresci2015", "cresci2017", "twibot20"])
    args = ap.parse_args()

    processed, results = Path(args.processed), Path(args.results)
    results.mkdir(exist_ok=True)
    data = {name: load(processed, name) for name in args.datasets}
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    rows, importances = [], []
    for train_name in args.datasets:
        Xa, ya, _, splits_a = data[train_name]
        for seed in SEEDS:
            tr = ids_for(splits_a[seed], "train", Xa.index)
            y_tr = ya.loc[tr]
            pos, neg = y_tr.sum(), len(y_tr) - y_tr.sum()
            model = XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                scale_pos_weight=neg / max(pos, 1),  # balance bots vs humans
                eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=-1,
            )
            model.fit(Xa.loc[tr], y_tr)
            if seed == SEEDS[0]:
                imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
                importances.append(imp.head(10).rename(train_name))

            for test_name in args.datasets:
                Xb, yb, overlap_b, splits_b = data[test_name]
                te = ids_for(splits_b[seed], "test", Xb.index)
                if test_name != train_name:
                    # never test on an account that also exists in the training dataset
                    te = te.difference(Xa.index)
                if len(te) == 0 or yb.loc[te].nunique() < 2:
                    print(f"{train_name:>12} -> {test_name:<12} seed={seed}  NOT EVALUABLE: "
                          f"after removing accounts shared with {train_name}, the test set has "
                          f"{len(te)} accounts and only one class")
                    rows.append({"time": stamp, "model": "xgboost", "features": "metadata",
                                 "train": train_name, "test": test_name, "seed": seed,
                                 "setting": "cross", "n_train": len(tr), "n_test": len(te),
                                 "test_bot_share": float(yb.loc[te].mean()) if len(te) else np.nan,
                                 "macro_f1": np.nan, "mcc": np.nan, "precision_bot": np.nan,
                                 "recall_bot": np.nan, "auc": np.nan, "accuracy": np.nan})
                    continue
                prob = model.predict_proba(Xb.loc[te])[:, 1]
                m = metrics(yb.loc[te].values, prob)
                rows.append({"time": stamp, "model": "xgboost", "features": "metadata",
                             "train": train_name, "test": test_name, "seed": seed,
                             "setting": "within" if train_name == test_name else "cross",
                             "n_train": len(tr), "n_test": len(te),
                             "test_bot_share": round(float(yb.loc[te].mean()), 3), **m})
                print(f"{train_name:>12} -> {test_name:<12} seed={seed}  "
                      f"macroF1={m['macro_f1']:.3f}  MCC={m['mcc']:.3f}  AUC={m['auc']:.3f}  n_test={len(te)}")

    runs = pd.DataFrame(rows)
    runs_path = results / "runs.csv"
    header = not runs_path.exists() or runs_path.stat().st_size == 0
    runs.to_csv(runs_path, mode="a", header=header, index=False)

    for metric in ["macro_f1", "mcc"]:
        mean = runs.pivot_table(index="train", columns="test", values=metric, aggfunc="mean")
        std = runs.pivot_table(index="train", columns="test", values=metric, aggfunc="std")
        mean = mean.loc[args.datasets, args.datasets]
        std = std.loc[args.datasets, args.datasets]
        table = (mean.round(3).astype(str) + " ± " + std.round(3).astype(str)).where(mean.notna(), "n/a")
        table.to_csv(results / f"xgb_matrix_{metric}.csv")
        print(f"\n{metric} (rows = trained on, columns = tested on, mean ± std over {len(SEEDS)} seeds)")
        print(table.to_string())

    pd.concat(importances, axis=1).to_csv(results / "xgb_importance.csv")
    print("\nTop features per training set (seed 42):")
    for imp in importances:
        print(f"  {imp.name}: " + ", ".join(imp.index[:5]))
    print(f"\nSaved to {results.resolve()}")


if __name__ == "__main__":
    main()
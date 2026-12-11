"""
prepare_data.py - Convert Cresci-2015, Cresci-2017 and the Kaggle "bot_detection_data.csv"
into one common format, flag accounts that appear in more than one dataset, and make
fixed train/val/test splits.

Usage (from the repo root):
    python src/prepare_data.py
    python src/prepare_data.py --raw data/raw --out data/processed --max-tweets 20

On Kaggle:
    python src/prepare_data.py --raw /kaggle/input/bot-datasets --out /kaggle/working/processed

Outputs (in --out):
    users_<dataset>.csv     one row per account, common columns + label (1 = bot, 0 = human)
    tweets_<dataset>.csv    up to --max-tweets tweets per account (user_id, text, created_at)
    splits/<dataset>_seed<k>.csv   user_id -> train / val / test (70/10/20, stratified)
    summary.csv             accounts, bots, humans, accounts with tweets, overlaps
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------------------
# Dataset definitions: folder name -> label (1 = bot, 0 = human)
# ----------------------------------------------------------------------------------
CRESCI_2015_GROUPS = {"E13": 0, "TFP": 0, "FSF": 1, "INT": 1, "TWT": 1}
CRESCI_2017_GROUPS = {
    "genuine_accounts": 0,
    "fake_followers": 1,
    "social_spambots_1": 1,
    "social_spambots_2": 1,
    "social_spambots_3": 1,
    "traditional_spambots_1": 1,
    "traditional_spambots_2": 1,
    "traditional_spambots_3": 1,
    "traditional_spambots_4": 1,
}

# Common user columns kept from the Cresci users.csv files
NUMERIC_COLS = ["statuses_count", "followers_count", "friends_count",
                "favourites_count", "listed_count"]
BOOL_COLS = ["default_profile", "default_profile_image", "geo_enabled",
             "verified", "protected"]
TEXT_COLS = ["screen_name", "name", "description", "location", "lang", "url", "created_at"]

USER_COLUMNS = (["dataset", "group", "user_id", "label"] + NUMERIC_COLS + BOOL_COLS + TEXT_COLS)

SEEDS = [42, 43, 44]

READ_KW = dict(dtype=str, encoding="utf-8", encoding_errors="replace",
               on_bad_lines="skip", low_memory=False)


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
def find_group_dir(root: Path, group: str) -> Path | None:
    """Find the deepest folder for a group, e.g. .../genuine_accounts.csv/genuine_accounts.csv/
    (Cresci archives often repeat the folder name). Returns the folder that holds users.csv."""
    candidates = [p.parent for p in root.rglob("users.csv")
                  if any(part.replace(".csv", "") == group for part in p.parent.parts[-2:])]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: len(p.parts))[-1]


def to_bool(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).str.strip().str.lower()
    return s.isin(["1", "true", "t", "yes"]).astype(int)


def to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.strip(), errors="coerce").fillna(0).astype(float)


def normalise_users(df: pd.DataFrame, dataset: str, group: str, label: int) -> pd.DataFrame:
    out = pd.DataFrame()
    out["user_id"] = df["id"].astype(str).str.strip()
    out["dataset"] = dataset
    out["group"] = group
    out["label"] = label
    for c in NUMERIC_COLS:
        out[c] = to_num(df[c]) if c in df else 0.0
    for c in BOOL_COLS:
        out[c] = to_bool(df[c]) if c in df else 0
    for c in TEXT_COLS:
        out[c] = df[c].fillna("") if c in df else ""
    return out[USER_COLUMNS]


def read_tweets(path: Path, user_ids: set, max_tweets: int, chunksize: int = 500_000) -> pd.DataFrame:
    """Stream a (possibly multi-GB) tweets.csv and keep the first max_tweets per user."""
    if not path.exists():
        return pd.DataFrame(columns=["user_id", "text", "created_at"])
    header = pd.read_csv(path, nrows=0, **READ_KW).columns
    usecols = [c for c in ["user_id", "text", "created_at", "timestamp"] if c in header]
    if "user_id" not in usecols or "text" not in usecols:
        print(f"   ! {path} has no user_id/text columns, skipping tweets")
        return pd.DataFrame(columns=["user_id", "text", "created_at"])

    kept, counts = [], {}
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, **READ_KW):
        chunk["user_id"] = chunk["user_id"].astype(str).str.strip()
        chunk = chunk[chunk["user_id"].isin(user_ids)]
        chunk = chunk.groupby("user_id", sort=False).head(max_tweets)
        # drop users that already have enough tweets from earlier chunks
        chunk = chunk[chunk["user_id"].map(lambda u: counts.get(u, 0) < max_tweets)]
        if chunk.empty:
            continue
        kept.append(chunk)
        for u, n in chunk["user_id"].value_counts().items():
            counts[u] = counts.get(u, 0) + n
    if not kept:
        return pd.DataFrame(columns=["user_id", "text", "created_at"])
    tw = pd.concat(kept, ignore_index=True).groupby("user_id", sort=False).head(max_tweets)
    if "created_at" not in tw and "timestamp" in tw:
        tw["created_at"] = tw["timestamp"]
    tw["text"] = tw["text"].fillna("")
    return tw[["user_id", "text", "created_at"]]


# ----------------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------------
def load_cresci(root: Path, dataset: str, groups: dict, max_tweets: int):
    users_all, tweets_all = [], []
    for group, label in groups.items():
        gdir = find_group_dir(root, group)
        if gdir is None:
            print(f"   ! {dataset}/{group}: users.csv not found, skipping")
            continue
        users = pd.read_csv(gdir / "users.csv", **READ_KW)
        users = normalise_users(users, dataset, group, label)
        users = users.drop_duplicates("user_id")
        tweets = read_tweets(gdir / "tweets.csv", set(users["user_id"]), max_tweets)
        print(f"   {dataset}/{group:<24} users={len(users):>6}  "
              f"with_tweets={tweets['user_id'].nunique():>6}  label={'bot' if label else 'human'}")
        users_all.append(users)
        tweets_all.append(tweets)
    users = pd.concat(users_all, ignore_index=True)
    # same id in two groups of one dataset (rare) -> keep the first
    users = users.drop_duplicates("user_id", keep="first")
    tweets = pd.concat(tweets_all, ignore_index=True)
    tweets = tweets[tweets["user_id"].isin(set(users["user_id"]))]
    return users, tweets


def load_twibot20(root: Path, max_tweets: int):
    """TwiBot-20: train.json / dev.json / test.json, each a list of
    {ID, profile{...}, tweet[...], neighbor{...}, domain[...], label}. support.json is unlabelled and skipped.
    Returns users, tweets and the official split (train / val / test)."""
    import json
    users_rows, tweet_rows, split_rows = [], [], []
    for fname, split in [("train.json", "train"), ("dev.json", "val"), ("test.json", "test")]:
        path = next(iter(root.rglob(fname)), None)
        if path is None:
            print(f"   ! twibot20: {fname} not found, skipping")
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            records = json.load(f)
        for r in records:
            prof = r.get("profile") or {}
            row = {k: (str(v).strip() if v is not None else "") for k, v in prof.items()}
            row["id"] = str(r.get("ID", row.get("id", ""))).strip()
            row["_label"] = int(str(r.get("label", "0")).strip() or 0)
            row["_domain"] = ";".join(r.get("domain") or [])
            users_rows.append(row)
            split_rows.append({"user_id": row["id"], "split": split})
            for t in (r.get("tweet") or [])[:max_tweets]:
                tweet_rows.append({"user_id": row["id"], "text": str(t).strip(), "created_at": ""})
        print(f"   twibot20/{split:<5} {fname:<10}          users={len(records):>6}")

    if not users_rows:
        raise SystemExit(f"twibot20: no train/dev/test.json found under {root}")
    raw = pd.DataFrame(users_rows)
    for c in ["None", "none"]:
        raw = raw.replace(c, "")
    users = pd.concat([
        normalise_users(raw[raw["_label"] == lab], "twibot20", "bot" if lab else "human", lab)
        for lab in (0, 1)
    ], ignore_index=True)
    users = users.merge(raw[["id", "_domain"]].rename(columns={"id": "user_id", "_domain": "domain"}),
                        on="user_id", how="left").drop_duplicates("user_id")
    tweets = pd.DataFrame(tweet_rows, columns=["user_id", "text", "created_at"])
    split = pd.DataFrame(split_rows).drop_duplicates("user_id")
    print(f"   twibot20 total                   users={len(users):>6}  bots={int(users['label'].sum()):>6}  "
          f"humans={int((users['label'] == 0).sum()):>6}  with_tweets={tweets['user_id'].nunique():>6}")
    return users, tweets, split


def load_kaggle(path: Path):
    df = pd.read_csv(path, **READ_KW)
    users = pd.DataFrame()
    users["user_id"] = df["User ID"].astype(str).str.strip()
    users["dataset"] = "kaggle_deepbot"
    users["group"] = "all"
    users["label"] = pd.to_numeric(df["Bot Label"], errors="coerce").fillna(0).astype(int)
    users["statuses_count"] = 0.0
    users["followers_count"] = to_num(df["Follower Count"])
    users["friends_count"] = 0.0
    users["favourites_count"] = 0.0
    users["listed_count"] = 0.0
    for c in BOOL_COLS:
        users[c] = 0
    users["verified"] = to_bool(df["Verified"])
    users["screen_name"] = df["Username"].fillna("")
    users["name"] = ""
    users["description"] = ""
    users["location"] = df["Location"].fillna("")
    users["lang"] = ""
    users["url"] = ""
    users["created_at"] = df["Created At"].fillna("")
    users = users[USER_COLUMNS]
    # dataset-specific columns, kept for the DeepBot reproduction
    users["retweet_count"] = to_num(df["Retweet Count"])
    users["mention_count"] = to_num(df["Mention Count"])
    users["hashtags"] = df["Hashtags"].fillna("")

    tweets = pd.DataFrame({"user_id": users["user_id"],
                           "text": df["Tweet"].fillna(""),
                           "created_at": df["Created At"].fillna("")})
    dup = users["user_id"].duplicated().sum()
    if dup:
        print(f"   ! kaggle_deepbot: {dup} repeated User IDs (kept first for users, all tweets kept)")
    users = users.drop_duplicates("user_id")
    print(f"   kaggle_deepbot{'':<18} users={len(users):>6}  "
          f"bots={int(users['label'].sum()):>6}  humans={int((users['label'] == 0).sum()):>6}")
    return users, tweets


# ----------------------------------------------------------------------------------
# Overlap and splits
# ----------------------------------------------------------------------------------
def flag_overlaps(datasets: dict) -> None:
    """Add column 'in_other_dataset' = 1 if the same user_id appears in another dataset.
    Use it to drop those accounts from the TEST set in cross-dataset experiments."""
    id_sets = {name: set(u["user_id"]) for name, (u, _) in datasets.items()}
    for name, (users, _) in datasets.items():
        others = set().union(*[s for n, s in id_sets.items() if n != name]) if len(id_sets) > 1 else set()
        users["in_other_dataset"] = users["user_id"].isin(others).astype(int)
        # label conflicts (same id, different label elsewhere) are worth reporting
        print(f"   {name:<16} overlapping accounts: {int(users['in_other_dataset'].sum())}")


def make_splits(users: pd.DataFrame, out_dir: Path, name: str, official: pd.DataFrame | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if official is not None:
        # Datasets with an official split (TwiBot-20) keep it; the same split is written for every seed,
        # so seeds then only change model initialisation.
        official = official[official["user_id"].isin(set(users["user_id"]))]
        for seed in SEEDS:
            official.to_csv(out_dir / f"{name}_seed{seed}.csv", index=False)
        return
    ids, y = users["user_id"].values, users["label"].values
    for seed in SEEDS:
        train_ids, temp_ids, _, y_temp = train_test_split(ids, y, test_size=0.30, stratify=y, random_state=seed)
        val_ids, test_ids = train_test_split(temp_ids, test_size=2 / 3, stratify=y_temp, random_state=seed)
        split = pd.concat([
            pd.DataFrame({"user_id": train_ids, "split": "train"}),
            pd.DataFrame({"user_id": val_ids, "split": "val"}),
            pd.DataFrame({"user_id": test_ids, "split": "test"}),
        ])
        split.to_csv(out_dir / f"{name}_seed{seed}.csv", index=False)


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--max-tweets", type=int, default=20)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    datasets = {}

    c15 = next((p for p in raw.iterdir() if p.is_dir() and "2015" in p.name), None)
    c17 = next((p for p in raw.iterdir() if p.is_dir() and "2017" in p.name), None)
    kag = next(iter(raw.rglob("bot_detection_data.csv")), None)
    tb20 = next((p for p in raw.iterdir() if p.is_dir() and "twibot" in p.name.lower() and "20" in p.name), None)
    official_splits = {}

    if c15:
        print("Loading Cresci-2015 ...")
        datasets["cresci2015"] = load_cresci(c15, "cresci2015", CRESCI_2015_GROUPS, args.max_tweets)
    if c17:
        print("Loading Cresci-2017 ...")
        datasets["cresci2017"] = load_cresci(c17, "cresci2017", CRESCI_2017_GROUPS, args.max_tweets)
    if tb20:
        print("Loading TwiBot-20 ...")
        u, t, s = load_twibot20(tb20, args.max_tweets)
        datasets["twibot20"] = (u, t)
        official_splits["twibot20"] = s
    if kag:
        print("Loading Kaggle (DeepBot) ...")
        datasets["kaggle_deepbot"] = load_kaggle(kag)
    if not datasets:
        raise SystemExit(f"No datasets found under {raw.resolve()}")

    print("Checking overlaps between datasets ...")
    flag_overlaps(datasets)

    print("Writing files ...")
    rows = []
    for name, (users, tweets) in datasets.items():
        users.to_csv(out / f"users_{name}.csv", index=False)
        tweets.to_csv(out / f"tweets_{name}.csv", index=False)
        make_splits(users, out / "splits", name, official_splits.get(name))
        rows.append({
            "dataset": name,
            "accounts": len(users),
            "bots": int(users["label"].sum()),
            "humans": int((users["label"] == 0).sum()),
            "accounts_with_tweets": tweets["user_id"].nunique(),
            "tweets_kept": len(tweets),
            "in_other_dataset": int(users["in_other_dataset"].sum()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nDone. Files are in {out.resolve()}")


if __name__ == "__main__":
    main()
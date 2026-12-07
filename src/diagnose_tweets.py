"""
diagnose_tweets.py - Why do only ~1,083 of 3,474 Cresci-2017 genuine accounts get tweets?
Compares three ways of reading the genuine_accounts tweets.csv.

Usage (from the repo root):
    python src/diagnose_tweets.py
"""

import csv
import sys
from pathlib import Path

import pandas as pd

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

root = Path("data/raw")
tweet_files = [p for p in root.rglob("tweets.csv") if "genuine_accounts" in str(p)]
user_files = [p for p in root.rglob("users.csv") if "genuine_accounts" in str(p)]
if not tweet_files:
    raise SystemExit("No genuine_accounts tweets.csv found under data/raw")
tweets_path, users_path = tweet_files[0], user_files[0]
print("tweets file:", tweets_path, f"({tweets_path.stat().st_size / 1e6:.0f} MB)")

user_ids = set(pd.read_csv(users_path, dtype=str)["id"].str.strip())
print("genuine users:", len(user_ids))

# 1) Plain line count (upper bound on rows; multi-line tweets inflate it)
with open(tweets_path, "rb") as f:
    lines = sum(1 for _ in f)
print(f"\n[1] raw lines in file: {lines:,}")

# 2) pandas C engine, as prepare_data.py reads it
ids_c = set()
rows_c = 0
for chunk in pd.read_csv(tweets_path, usecols=["user_id"], dtype=str, chunksize=500_000,
                         on_bad_lines="skip", encoding_errors="replace"):
    rows_c += len(chunk)
    ids_c |= set(chunk["user_id"].str.strip())
print(f"[2] pandas (C engine): rows={rows_c:,}  distinct user_ids={len(ids_c):,}  "
      f"matching genuine users={len(ids_c & user_ids):,}")

# 3) Python csv module, tolerant of odd quoting
ids_py = set()
rows_py = 0
bad = 0
with open(tweets_path, "r", encoding="utf-8", errors="replace", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    uid_col = header.index("user_id")
    for row in reader:
        rows_py += 1
        if len(row) != len(header):
            bad += 1
            continue
        ids_py.add(row[uid_col].strip())
print(f"[3] python csv: rows={rows_py:,}  wrong-length rows={bad:,}  distinct user_ids={len(ids_py):,}  "
      f"matching genuine users={len(ids_py & user_ids):,}")

# Example user_id values, to spot format problems (e.g. '1.23E+09' or extra quotes)
print("\nsample user_id values from tweets:", list(ids_py)[:5])
print("sample id values from users:     ", list(user_ids)[:5])

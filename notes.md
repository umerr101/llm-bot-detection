\# Research log



\## 2026-12-07 – Datasets downloaded (data/raw, not on GitHub)



| Dataset | Group | Label | Users | Source |

|---|---|---|---|---|

| Cresci-2015 | E13 | human | 1,481 | Botometer Bot Repository |

| Cresci-2015 | TFP | human | 469 | |

| Cresci-2015 | FSF | bot | 1,169 | |

| Cresci-2015 | INT | bot | 1,337 | |

| Cresci-2015 | TWT | bot | 845 | |

| Cresci-2017 | genuine\_accounts | human | 3,474 | Botometer Bot Repository |

| Cresci-2017 | fake\_followers | bot | 3,351 | |

| Cresci-2017 | social\_spambots\_1/2/3 | bot | 991 / 3,457 / 464 | |

| Cresci-2017 | traditional\_spambots\_1/2/3/4 | bot | 1,000 / 100 / 403 / 1,128 | |

| Kaggle (DeepBot) | bot\_detection\_data.csv | Bot Label | \~50,000 rows | Kaggle |



\## Observations

\- Cresci-2017 fake\_followers (3,351) = Cresci-2015 FSF + INT + TWT (1,169 + 1,337 + 845) → likely the same accounts. Must remove overlap in cross-dataset tests.

\- Kaggle (DeepBot) data: tweets look like random Faker text ("Station activity person against natural majority..."), fake place names → possibly synthetic. To verify with a quick model check.

\- Columns: Cresci users.csv has full profile fields; tweets.csv has user\_id, text, created\_at. Kaggle has one tweet per row plus Retweet/Mention/Follower Count, Verified, Bot Label.
- Cresci-2017 public release: genuine\_accounts tweets.csv covers only 1,083 / 3,474 users

&#x20; (2.84M tweets, verified with 3 readers). traditional\_spambots\_2/3/4 have no tweets.

&#x20; → Text experiments on Cresci-2017 use the with-tweets subset (1,083 humans / 9,114 bots);

&#x20;   report macro-F1 + MCC, use class weights.



\## Next

\- Run src/prepare\_data.py → data/processed

\- Synthetic-data check on Kaggle file

\- XGBoost metadata baseline


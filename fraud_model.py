"""Week 3: PageRank, cycle detection and an XGBoost fraud classifier.

Needs the outputs of the earlier scripts:
    python generate_data.py
    python network_metrics.py    -> account_metrics.csv
    python graph_embeddings.py   -> embeddings.csv

Writes risk_scores.csv (one row per account) and prints an honest evaluation.
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

DATA_DIR = Path("data")

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
tx = pd.read_csv(DATA_DIR / "transactions.csv")
metrics = pd.read_csv("account_metrics.csv")
emb = pd.read_csv("embeddings.csv")

# ---------- 1) PageRank (weighted by amount) ----------
flow = nx.DiGraph()
flow.add_nodes_from(accounts["account_id"])
for r in tx.itertuples(index=False):
    if flow.has_edge(r.src, r.dst):
        flow[r.src][r.dst]["weight"] += r.amount
    else:
        flow.add_edge(r.src, r.dst, weight=r.amount)

pagerank = nx.pagerank(flow, weight="weight")

# ---------- 2) Personalized PageRank from a few KNOWN fraud accounts ----------
fraud_ids = sorted(accounts.loc[accounts["is_fraud"] == 1, "account_id"])
seeds = fraud_ids[:3]
held_out = fraud_ids[3:]
personalization = {a: (1.0 if a in seeds else 0.0) for a in flow.nodes}
ppr = nx.pagerank(flow, weight="weight", personalization=personalization)
ppr_rank = pd.Series(ppr).rank(ascending=False, method="min")
print("Personalized PageRank (seeded with 3 known fraud accounts)")
print(f"  Rank of the other {len(held_out)} fraud accounts among {len(ppr)}: "
      f"{sorted(int(ppr_rank[a]) for a in held_out)}")

# ---------- 3) Cycle detection on large transfers ----------
LARGE_TX = 5000
money = nx.DiGraph()
for r in tx.itertuples(index=False):
    if r.amount >= LARGE_TX:
        money.add_edge(r.src, r.dst)
in_cycle = set()
for comp in nx.strongly_connected_components(money):
    if len(comp) >= 4:
        for c in nx.simple_cycles(money.subgraph(comp), length_bound=10):
            if len(c) >= 4:
                in_cycle.update(c)
print(f"\nCycle detector flagged {len(in_cycle)} accounts "
      f"({len(in_cycle & set(fraud_ids))} of {len(fraud_ids)} real fraud accounts)")

# ---------- 4) Feature table ----------
df = metrics.merge(emb, on="account_id")
df["pagerank"] = df["account_id"].map(pagerank)
feature_cols = [c for c in df.columns if c.startswith("dim_")] + [
    "in_degree", "out_degree", "total_amount", "betweenness",
    "shared_device_peers", "pagerank",
]
X = df[feature_cols].to_numpy()
y = df["is_fraud"].to_numpy()

# ---------- 5) XGBoost with cross-validation (out-of-fold scores) ----------
oof = np.zeros(len(df))
skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
for train_idx, test_idx in skf.split(X, y):
    model = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.1,
        scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
        eval_metric="logloss", random_state=42,
    )
    model.fit(X[train_idx], y[train_idx])
    oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]

df["fraud_probability"] = oof.round(4)
df["in_cycle"] = df["account_id"].isin(in_cycle).astype(int)

auc = roc_auc_score(y, oof)
ap = average_precision_score(y, oof)
top8 = df.nlargest(8, "fraud_probability")
print(f"\nXGBoost (4-fold cross-validated)")
print(f"  ROC-AUC: {auc:.3f}   Average precision: {ap:.3f}")
print(f"  Real fraud accounts among the 8 highest scores: {int(top8['is_fraud'].sum())} of 8")

# ---------- 6) Save ----------
out = df[["account_id", "is_fraud", "fraud_probability", "in_cycle", "pagerank",
          "total_amount", "betweenness", "shared_device_peers", "community"]]
out = out.sort_values("fraud_probability", ascending=False)
out.to_csv("risk_scores.csv", index=False)
print("\nSaved risk_scores.csv")
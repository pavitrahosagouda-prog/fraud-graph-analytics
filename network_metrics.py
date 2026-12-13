"""Week 2: network metrics and community detection on the transaction graph.

Reads data/*.csv, builds an account-to-account graph, then reports:
  - node degree, weighted degree, betweenness centrality
  - Louvain communities, and how well they match the planted fraud ring
Writes the per-account results to account_metrics.csv
"""
from pathlib import Path

import networkx as nx
import pandas as pd

DATA_DIR = Path("data")

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
tx = pd.read_csv(DATA_DIR / "transactions.csv")
links = pd.read_csv(DATA_DIR / "account_device.csv")

# Directed money-flow graph (amounts added up per account pair)
flow = nx.DiGraph()
flow.add_nodes_from(accounts["account_id"])
for row in tx.itertuples(index=False):
    if flow.has_edge(row.src, row.dst):
        flow[row.src][row.dst]["weight"] += row.amount
    else:
        flow.add_edge(row.src, row.dst, weight=row.amount)

# ---- 1) Basic metrics ----
in_deg = dict(flow.in_degree())
out_deg = dict(flow.out_degree())
strength = dict(flow.degree(weight="weight"))
betweenness = nx.betweenness_centrality(flow, weight=None)

# Shared-device count per account
dev_count = links.groupby("device_id")["account_id"].transform("count")
links["shared_with"] = dev_count - 1
shared = links.set_index("account_id")["shared_with"].to_dict()

# ---- 2) Louvain communities on the undirected version ----
undirected = nx.Graph()
undirected.add_nodes_from(flow.nodes)
for u, v, d in flow.edges(data=True):
    w = d["weight"]
    if undirected.has_edge(u, v):
        undirected[u][v]["weight"] += w
    else:
        undirected.add_edge(u, v, weight=w)

communities = nx.community.louvain_communities(undirected, weight="weight", seed=42)
community_of = {n: i for i, c in enumerate(communities) for n in c}

# ---- 3) Results table ----
df = accounts[["account_id", "is_fraud"]].copy()
df["in_degree"] = df["account_id"].map(in_deg)
df["out_degree"] = df["account_id"].map(out_deg)
df["total_amount"] = df["account_id"].map(strength).round(2)
df["betweenness"] = df["account_id"].map(betweenness).round(5)
df["shared_device_peers"] = df["account_id"].map(shared).fillna(0).astype(int)
df["community"] = df["account_id"].map(community_of)
df.to_csv("account_metrics.csv", index=False)

# ---- 4) Report ----
print(f"Accounts: {len(df)}  |  Communities found: {len(communities)}")

print("\nTop 5 accounts by total money moved:")
print(df.sort_values("total_amount", ascending=False).head(5)[
    ["account_id", "total_amount", "is_fraud"]].to_string(index=False))

print("\nTop 5 accounts by betweenness:")
print(df.sort_values("betweenness", ascending=False).head(5)[
    ["account_id", "betweenness", "is_fraud"]].to_string(index=False))

fraud_ids = set(df.loc[df["is_fraud"] == 1, "account_id"])
fraud_comms = df[df["is_fraud"] == 1]["community"].value_counts()
print(f"\nPlanted fraud accounts: {len(fraud_ids)}")
print("Community of each fraud account (community id -> how many):")
print(fraud_comms.to_string())
best = fraud_comms.index[0]
size = (df["community"] == best).sum()
print(f"\nLargest fraud group sits in community {best} "
      f"({fraud_comms.iloc[0]} of {len(fraud_ids)} fraud accounts, community size {size})")
"""Week 2: structural embeddings for every account (DeepWalk-style).

Idea: random walks on the money-flow graph (heavier transfers are followed more
often) show which accounts live close together. Accounts that appear in the same
walks get similar vectors. We turn walk co-occurrence into PPMI values and
compress them with SVD. Only numpy, pandas and networkx are needed.

Output: embeddings.csv  (one row per account, columns dim_0 ... dim_15)
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
DIMS = 16
WALKS_PER_NODE = 20
WALK_LENGTH = 15
WINDOW = 3
SEED = 42

rng = np.random.default_rng(SEED)

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
tx = pd.read_csv(DATA_DIR / "transactions.csv")

ids = accounts["account_id"].tolist()
index = {a: i for i, a in enumerate(ids)}
n = len(ids)

# Weighted undirected graph: weight = total amount sent between the pair
G = nx.Graph()
G.add_nodes_from(ids)
for row in tx.itertuples(index=False):
    if G.has_edge(row.src, row.dst):
        G[row.src][row.dst]["weight"] += row.amount
    else:
        G.add_edge(row.src, row.dst, weight=row.amount)

# Pre-compute neighbours and transition probabilities
neighbors = {}
probs = {}
for node in G.nodes:
    nbrs = list(G[node])
    if nbrs:
        w = np.array([G[node][m]["weight"] for m in nbrs], dtype=float)
        neighbors[node] = nbrs
        probs[node] = w / w.sum()


def random_walk(start):
    walk = [start]
    for _ in range(WALK_LENGTH - 1):
        cur = walk[-1]
        if cur not in neighbors:
            break
        walk.append(rng.choice(neighbors[cur], p=probs[cur]))
    return walk


# Co-occurrence counts from the walks
cooc = np.zeros((n, n))
for node in ids:
    for _ in range(WALKS_PER_NODE):
        walk = random_walk(node)
        for i, a in enumerate(walk):
            for b in walk[i + 1 : i + 1 + WINDOW]:
                cooc[index[a], index[b]] += 1
                cooc[index[b], index[a]] += 1

# Positive pointwise mutual information, then SVD
total = cooc.sum()
row = cooc.sum(axis=1, keepdims=True)
col = cooc.sum(axis=0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((cooc * total) / (row * col))
ppmi = np.nan_to_num(np.maximum(pmi, 0), nan=0.0, posinf=0.0, neginf=0.0)

U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
emb = U[:, :DIMS] * np.sqrt(S[:DIMS])

emb_df = pd.DataFrame(emb, columns=[f"dim_{i}" for i in range(DIMS)])
emb_df.insert(0, "account_id", ids)
emb_df.to_csv("embeddings.csv", index=False)
print(f"Saved embeddings.csv: {emb.shape[0]} accounts x {emb.shape[1]} dimensions")

# ---- Check: do fraud accounts end up close together? ----
norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
sim = norm @ norm.T
is_fraud = accounts["is_fraud"].to_numpy() == 1
fraud_idx = np.where(is_fraud)[0]
other_idx = np.where(~is_fraud)[0]

within = sim[np.ix_(fraud_idx, fraud_idx)]
within_mean = (within.sum() - len(fraud_idx)) / (len(fraud_idx) * (len(fraud_idx) - 1))
cross_mean = sim[np.ix_(fraud_idx, other_idx)].mean()
print(f"\nAverage similarity, fraud to fraud:     {within_mean:.3f}")
print(f"Average similarity, fraud to non-fraud: {cross_mean:.3f}")

# For each fraud account: how many of its 7 nearest neighbours are also fraud?
hits = []
for i in fraud_idx:
    order = np.argsort(-sim[i])
    nearest = [j for j in order if j != i][: len(fraud_idx) - 1]
    hits.append(sum(is_fraud[j] for j in nearest))
print(f"Nearest-neighbour check: on average {np.mean(hits):.1f} of "
      f"{len(fraud_idx) - 1} nearest accounts to a fraud account are also fraud")
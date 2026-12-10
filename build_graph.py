"""Build the property graph with NetworkX and run basic fraud-ring checks."""
import pickle
from pathlib import Path

import networkx as nx
import pandas as pd

DATA_DIR = Path("data")

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
devices = pd.read_csv(DATA_DIR / "devices.csv")
links = pd.read_csv(DATA_DIR / "account_device.csv")
tx = pd.read_csv(DATA_DIR / "transactions.csv")

G = nx.MultiDiGraph()

for row in accounts.itertuples(index=False):
    G.add_node(row.account_id, kind="Account", country=row.country, is_fraud=int(row.is_fraud))

for row in devices.itertuples(index=False):
    G.add_node(row.device_id, kind="Device", device_type=row.device_type)

for row in links.itertuples(index=False):
    G.add_edge(row.account_id, row.device_id, kind="USES")

for row in tx.itertuples(index=False):
    G.add_edge(row.src, row.dst, kind="SENT", tx_id=row.tx_id, amount=float(row.amount))

lines = []
lines.append(f"Nodes: {G.number_of_nodes()}")
lines.append(f"Edges: {G.number_of_edges()}")

# 1) Devices shared by many accounts
device_use = {}
for u, v, d in G.edges(data=True):
    if d["kind"] == "USES":
        device_use.setdefault(v, []).append(u)
shared = {d: a for d, a in device_use.items() if len(a) >= 3}
lines.append(f"\nDevices shared by 3+ accounts: {len(shared)} (top 5 shown)")
for d, a in sorted(shared.items(), key=lambda x: -len(x[1]))[:5]:
    lines.append(f"  {d}: {len(a)} accounts -> {a}")

# 2) Circular money flows (large transfers only)
LARGE_TX = 5000
money = nx.DiGraph()
for u, v, d in G.edges(data=True):
    if d["kind"] == "SENT" and d["amount"] >= LARGE_TX:
        money.add_edge(u, v)

cycles = []
for comp in nx.strongly_connected_components(money):
    if len(comp) < 4:
        continue
    sub = money.subgraph(comp)
    cycles.extend(c for c in nx.simple_cycles(sub, length_bound=10) if len(c) >= 4)

lines.append(f"\nMoney cycles (length 4-10, transfers >= {LARGE_TX}): {len(cycles)}")
for c in cycles[:5]:
    lines.append("  " + " -> ".join(c) + f" -> {c[0]}")

# 3) Compare with the planted labels
flagged = set()
for c in cycles:
    flagged.update(c)
truth = {n for n, d in G.nodes(data=True) if d.get("is_fraud") == 1}
lines.append(f"\nAccounts in cycles: {len(flagged)}")
lines.append(f"Planted fraud accounts: {len(truth)}")
lines.append(f"Overlap (caught): {len(flagged & truth)}")

summary = "\n".join(lines)
print(summary)

Path("graph_summary.txt").write_text(summary + "\n")
with open("graph.pkl", "wb") as f:
    pickle.dump(G, f)
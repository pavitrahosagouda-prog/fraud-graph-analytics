# Deep Graph Network Analytics for Syndicated Fraud Detection

Zaalima Development internship, Data Analytics Project 3.

## What this project does
Rule-based checks miss fraud rings that spread money across many accounts and shared devices. This project models transactions as a graph and uses graph analytics to find those rings.

## Week 1 (done)
- `generate_data.py` builds a synthetic dataset (accounts, devices, transactions) with one planted fraud ring
- `build_graph.py` builds the graph in NetworkX, finds devices shared by many accounts, and detects circular money flows

## Graph data model
- Nodes: `Account`, `Device`
- Edges: `(Account)-[:SENT {amount}]->(Account)` and `(Account)-[:USES]->(Device)`

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy networkx neo4j
python generate_data.py
python build_graph.py
```

## Result so far
The cycle detection finds all 8 planted fraud accounts in a closed loop of large transfers.

## Roadmap
- Week 2: network metrics, Louvain/Leiden communities, Node2Vec embeddings
- Week 3: PageRank variants, cycle and flow detection, XGBoost classifier
- Week 4: dashboard, risk-score API, fraud taxonomy report
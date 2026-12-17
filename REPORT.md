# Deep Graph Network Analytics for Syndicated Fraud Detection

Zaalima Development internship, Data Analytics Project 3.

Detects fraud rings by modelling transactions as a graph: money cycles, shared devices, communities, embeddings and an XGBoost classifier.

## Files
| File | What it does |
|---|---|
| `generate_data.py` | Builds a synthetic dataset with one planted fraud ring |
| `build_graph.py` | Builds the NetworkX graph, finds shared devices and money cycles |
| `load_neo4j.py` | Loads the data into Neo4j (written, not completed) |
| `network_metrics.py` | Degree, betweenness and Louvain communities |
| `graph_embeddings.py` | Random-walk embeddings for each account |
| `fraud_model.py` | PageRank, cycle detection and the XGBoost classifier |
| `dashboard.py` | Streamlit investigator dashboard |
| `api.py` | FastAPI risk-score endpoint |
| `REPORT.md` | Fraud taxonomy report |

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy networkx neo4j scikit-learn xgboost streamlit plotly fastapi uvicorn
python generate_data.py
python network_metrics.py
python graph_embeddings.py
python fraud_model.py
streamlit run dashboard.py
uvicorn api:app
```

## Results
- Cycle detection finds all 8 planted fraud accounts.
- XGBoost (4-fold cross-validated): ROC-AUC 0.94, 7 of the top 8 scores are real fraud.
- See `REPORT.md` for the full analysis and limitations.
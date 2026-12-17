"""Week 4: investigator dashboard (Streamlit).

Run with:  streamlit run dashboard.py
Needs risk_scores.csv (from fraud_model.py) and the data/ folder.
"""
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Fraud Ring Investigator", layout="wide")
st.title("Fraud Ring Investigator")
st.caption("Graph-based fraud detection: risk scores, communities and money flows")

scores = pd.read_csv("risk_scores.csv")
tx = pd.read_csv(Path("data") / "transactions.csv")

# ---- Sidebar controls ----
st.sidebar.header("Filters")
threshold = st.sidebar.slider("Risk threshold", 0.0, 1.0, 0.5, 0.05)
flagged = scores[scores["fraud_probability"] >= threshold]

c1, c2, c3 = st.columns(3)
c1.metric("Accounts scored", len(scores))
c2.metric("Flagged at threshold", len(flagged))
c3.metric("Flagged in a money cycle", int(flagged["in_cycle"].sum()))

st.subheader("Highest-risk accounts")
st.dataframe(
    scores.head(15)[["account_id", "fraud_probability", "in_cycle", "community",
                     "total_amount", "shared_device_peers"]],
    width="stretch", hide_index=True,
)

# ---- Network view of one community ----
st.subheader("Explore a cluster")
default_comm = int(scores.iloc[0]["community"])
communities = sorted(scores["community"].unique())
community = st.selectbox("Community", communities, index=communities.index(default_comm))

members = set(scores.loc[scores["community"] == community, "account_id"])
sub_tx = tx[tx["src"].isin(members) & tx["dst"].isin(members)]

G = nx.DiGraph()
G.add_nodes_from(members)
for r in sub_tx.itertuples(index=False):
    if G.has_edge(r.src, r.dst):
        G[r.src][r.dst]["amount"] += r.amount
    else:
        G.add_edge(r.src, r.dst, amount=r.amount)

pos = nx.spring_layout(G, seed=7, k=0.9)
risk = scores.set_index("account_id")["fraud_probability"]

edge_x, edge_y = [], []
for u, v in G.edges():
    edge_x += [pos[u][0], pos[v][0], None]
    edge_y += [pos[u][1], pos[v][1], None]

fig = go.Figure()
fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                         line=dict(width=0.8, color="#9ca3af"), hoverinfo="none"))
fig.add_trace(go.Scatter(
    x=[pos[n][0] for n in G.nodes()], y=[pos[n][1] for n in G.nodes()],
    mode="markers+text", text=[n for n in G.nodes()], textposition="top center",
    marker=dict(size=[12 + 30 * risk.get(n, 0) for n in G.nodes()],
                color=[risk.get(n, 0) for n in G.nodes()], colorscale="OrRd",
                cmin=0, cmax=1, showscale=True, colorbar=dict(title="Risk")),
    hovertext=[f"{n}: risk {risk.get(n, 0):.2f}" for n in G.nodes()], hoverinfo="text",
))
fig.update_layout(showlegend=False, height=520, margin=dict(l=10, r=10, t=10, b=10),
                  xaxis=dict(visible=False), yaxis=dict(visible=False))
st.plotly_chart(fig, width="stretch")
st.caption("Node size and colour show fraud probability. Lines are transfers between accounts.")
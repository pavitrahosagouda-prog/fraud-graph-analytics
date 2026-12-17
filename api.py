"""Week 4: fraud risk API (FastAPI).

Run with:  uvicorn api:app --reload
Then open: http://127.0.0.1:8000/docs
"""
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Fraud Risk API")

scores = pd.read_csv("risk_scores.csv").set_index("account_id")
tx = pd.read_csv(Path("data") / "transactions.csv")


def level(p: float) -> str:
    if p >= 0.7:
        return "HIGH"
    if p >= 0.3:
        return "MEDIUM"
    return "LOW"


@app.get("/")
def root():
    return {"message": "Fraud Risk API. Try /risk/A0013 or /docs"}


@app.get("/risk/{account_id}")
def risk(account_id: str):
    if account_id not in scores.index:
        raise HTTPException(status_code=404, detail="Unknown account")
    row = scores.loc[account_id]

    # Immediate graph neighbourhood: counterparties and their scores
    partners = set(tx.loc[tx["src"] == account_id, "dst"]) | set(
        tx.loc[tx["dst"] == account_id, "src"]
    )
    neighbours = scores.loc[scores.index.isin(partners), "fraud_probability"]
    return {
        "account_id": account_id,
        "fraud_probability": float(row["fraud_probability"]),
        "risk_level": level(float(row["fraud_probability"])),
        "in_money_cycle": bool(row["in_cycle"]),
        "community": int(row["community"]),
        "counterparties": len(partners),
        "high_risk_counterparties": int((neighbours >= 0.5).sum()),
    }
"""Load the CSV data into Neo4j (AuraDB Free or local).

Set these environment variables first:
    NEO4J_URI       e.g. neo4j+s://xxxxxxxx.databases.neo4j.io
    NEO4J_USER      usually neo4j
    NEO4J_PASSWORD  the password shown when you create the instance
"""
import os
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

DATA_DIR = Path("data")

uri = os.environ["NEO4J_URI"]
user = os.environ.get("NEO4J_USER", "neo4j")
password = os.environ["NEO4J_PASSWORD"]

accounts = pd.read_csv(DATA_DIR / "accounts.csv").to_dict("records")
devices = pd.read_csv(DATA_DIR / "devices.csv").to_dict("records")
links = pd.read_csv(DATA_DIR / "account_device.csv").to_dict("records")
tx = pd.read_csv(DATA_DIR / "transactions.csv").to_dict("records")


def batches(rows, size=500):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


driver = GraphDatabase.driver(uri, auth=(user, password))

with driver.session() as s:
    s.run("CREATE CONSTRAINT acc IF NOT EXISTS FOR (a:Account) REQUIRE a.account_id IS UNIQUE")
    s.run("CREATE CONSTRAINT dev IF NOT EXISTS FOR (d:Device) REQUIRE d.device_id IS UNIQUE")

    for b in batches(accounts):
        s.run(
            "UNWIND $rows AS r MERGE (a:Account {account_id: r.account_id}) "
            "SET a.country = r.country, a.is_fraud = r.is_fraud",
            rows=b,
        )
    for b in batches(devices):
        s.run(
            "UNWIND $rows AS r MERGE (d:Device {device_id: r.device_id}) "
            "SET d.device_type = r.device_type",
            rows=b,
        )
    for b in batches(links):
        s.run(
            "UNWIND $rows AS r "
            "MATCH (a:Account {account_id: r.account_id}), (d:Device {device_id: r.device_id}) "
            "MERGE (a)-[:USES]->(d)",
            rows=b,
        )
    for b in batches(tx):
        s.run(
            "UNWIND $rows AS r "
            "MATCH (a:Account {account_id: r.src}), (b:Account {account_id: r.dst}) "
            "MERGE (a)-[t:SENT {tx_id: r.tx_id}]->(b) "
            "SET t.amount = r.amount, t.timestamp = r.timestamp",
            rows=b,
        )

    print("Nodes:", s.run("MATCH (n) RETURN count(n) AS c").single()["c"])
    print("Relationships:", s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"])

driver.close()
print("Done.")
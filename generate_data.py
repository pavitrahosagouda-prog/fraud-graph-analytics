"""Generate a synthetic transaction dataset with a planted fraud ring."""
import random
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

N_ACCOUNTS = 500
N_DEVICES = 350
N_TX = 3000
RING_SIZE = 8

# ---------- Accounts ----------
account_ids = [f"A{i:04d}" for i in range(N_ACCOUNTS)]
accounts = pd.DataFrame(
    {
        "account_id": account_ids,
        "country": random.choices(["IN", "US", "UK", "SG"], k=N_ACCOUNTS),
        "created_at": pd.to_datetime("2025-01-01")
        + pd.to_timedelta(np.random.randint(0, 600, N_ACCOUNTS), unit="D"),
        "is_fraud": 0,
    }
)

ring = random.sample(account_ids, RING_SIZE)
accounts.loc[accounts["account_id"].isin(ring), "is_fraud"] = 1

# ---------- Devices ----------
device_ids = [f"D{i:04d}" for i in range(N_DEVICES)]
devices = pd.DataFrame(
    {
        "device_id": device_ids,
        "device_type": random.choices(["android", "ios", "web"], k=N_DEVICES),
    }
)
ring_devices = ["D_RING1", "D_RING2"]
devices = pd.concat(
    [
        devices,
        pd.DataFrame({"device_id": ring_devices, "device_type": ["android", "android"]}),
    ],
    ignore_index=True,
)

# ---------- Account -> Device links ----------
links = []
for acc in account_ids:
    if acc in ring:
        links.append((acc, random.choice(ring_devices)))
    else:
        links.append((acc, random.choice(device_ids)))
account_device = pd.DataFrame(links, columns=["account_id", "device_id"])

# ---------- Transactions ----------
start = pd.Timestamp("2026-09-01")
tx = []
for i in range(N_TX):
    src, dst = random.sample(account_ids, 2)
    tx.append(
        {
            "tx_id": f"T{i:05d}",
            "src": src,
            "dst": dst,
            "amount": round(float(np.random.lognormal(5, 1)), 2),
            "timestamp": start + pd.Timedelta(minutes=int(np.random.randint(0, 60 * 24 * 60))),
        }
    )

# Circular money movement inside the ring, 5 laps
n = len(tx)
for lap in range(5):
    for j in range(RING_SIZE):
        tx.append(
            {
                "tx_id": f"T{n:05d}",
                "src": ring[j],
                "dst": ring[(j + 1) % RING_SIZE],
                "amount": round(random.uniform(9000, 9900), 2),
                "timestamp": start + pd.Timedelta(days=lap * 5, hours=j),
            }
        )
        n += 1

transactions = pd.DataFrame(tx).sort_values("timestamp")

accounts.to_csv(DATA_DIR / "accounts.csv", index=False)
devices.to_csv(DATA_DIR / "devices.csv", index=False)
account_device.to_csv(DATA_DIR / "account_device.csv", index=False)
transactions.to_csv(DATA_DIR / "transactions.csv", index=False)

print(f"accounts: {len(accounts)}")
print(f"devices: {len(devices)}")
print(f"account_device links: {len(account_device)}")
print(f"transactions: {len(transactions)}")
print(f"planted fraud ring: {ring}")
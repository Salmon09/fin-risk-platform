"""Replay creditcard.csv into Kafka topic 'transactions' as a live stream.
python producer.py --csv ../data/creditcard.csv --rate 20 --limit 5000
Adds synthetic account / country / merchant fields so the Drools rules have something to act on.
"""
import argparse
import json
import random
import time
import uuid

import pandas as pd
from kafka import KafkaProducer

COUNTRIES = ["IN"] * 90 + ["US", "GB", "AE", "SG", "KP", "IR", "RU"]
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="../data/creditcard.csv")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--rate", type=float, default=20, help="messages per second")
    ap.add_argument("--limit", type=int, default=5000)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    # oversample frauds so the demo shows alerts
    df = pd.concat([df[df.Class == 0].sample(a.limit, random_state=1),
                    df[df.Class == 1].sample(min(200, int(df.Class.sum())), random_state=1)]).sample(frac=1)

    prod = KafkaProducer(bootstrap_servers=a.bootstrap,
                         value_serializer=lambda v: json.dumps(v).encode(), key_serializer=str.encode)
    accounts = [f"ACC{n:05d}" for n in range(300)]
    for _, row in df.iterrows():
        acc = random.choice(accounts)
        msg = {"txnId": str(uuid.uuid4()), "accountId": acc,
               "amount": float(row.Amount) * random.choice([1, 1, 1, 1, 50]),  # some large-value txns
               "country": random.choice(COUNTRIES), "merchantCategory": random.choice(["grocery", "travel", "crypto", "electronics", "fuel"]),
               "timestamp": int(time.time() * 1000), "label": int(row.Class),
               "features": {f: float(row[f]) for f in FEATURES}}
        prod.send("transactions", key=acc, value=msg)
        time.sleep(1 / a.rate)
    prod.flush()
    print("done")

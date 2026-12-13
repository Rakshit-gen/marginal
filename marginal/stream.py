"""Event ingestion through Kafka into bronze Delta.

  replay()  publishes the simulator's raw tables to one topic per table, as
            JSON keyed by user_id (so a user's events stay ordered within a
            partition), the way app and partner events would arrive.
  ingest()  Spark Structured Streaming reads every topic from the earliest
            offset with an availableNow trigger, parses JSON against the raw
            schema and appends to bronze Delta, with a checkpoint per table so
            a rerun only picks up new offsets.

    python -m marginal.stream --data data --bootstrap localhost:9092
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from marginal.pipeline import BRONZE, spark_session

KAFKA_PKG = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1"
PREFIX = "marginal."


def replay(data: Path, bootstrap: str) -> dict:
    from kafka import KafkaProducer
    from kafka.admin import KafkaAdminClient, NewTopic

    admin = KafkaAdminClient(bootstrap_servers=bootstrap)
    existing = set(admin.list_topics())
    admin.create_topics([NewTopic(PREFIX + t, num_partitions=4, replication_factor=1) for t in BRONZE if PREFIX + t not in existing])
    admin.close()
    prod = KafkaProducer(bootstrap_servers=bootstrap, linger_ms=20, batch_size=512 * 1024, acks=1)
    sent = {}
    t0 = time.perf_counter()
    for t in BRONZE:
        df = pd.read_parquet(data / "raw" / f"{t}.parquet")
        lines = df.to_json(orient="records", lines=True, date_format="iso", date_unit="us", double_precision=15).splitlines()
        keys = df["user_id"].astype(str).str.encode("utf-8").tolist()
        for k, v in zip(keys, lines):
            prod.send(PREFIX + t, key=k, value=v.encode("utf-8"))
        sent[t] = len(lines)
    prod.flush()
    prod.close()
    return {"messages": sent, "seconds": round(time.perf_counter() - t0, 2)}


def consume(data: Path, bootstrap: str) -> dict:
    spark = spark_session("marginal-ingest", packages=[KAFKA_PKG])
    counts = {}
    for t in BRONZE:
        schema = spark.read.parquet(str(data / "raw" / f"{t}.parquet")).schema
        q = (spark.readStream.format("kafka")
             .option("kafka.bootstrap.servers", bootstrap)
             .option("subscribe", PREFIX + t)
             .option("startingOffsets", "earliest")
             .load()
             .select(F.from_json(F.col("value").cast("string"), schema).alias("r"))
             .select("r.*")
             .writeStream.format("delta")
             .option("checkpointLocation", str(data / "checkpoints" / t))
             .outputMode("append")
             .trigger(availableNow=True)
             .start(str(data / "bronze" / t)))
        q.awaitTermination()
        counts[t] = spark.read.format("delta").load(str(data / "bronze" / t)).count()
    spark.stop()
    return counts


def ingest(data: Path, bootstrap: str = "localhost:9092") -> dict:
    out = {"source": "kafka", "replay": replay(data, bootstrap)}
    t0 = time.perf_counter()
    out["bronze_rows"] = consume(data, bootstrap)
    out["consume_seconds"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--bootstrap", default="localhost:9092")
    a = ap.parse_args()
    print(ingest(a.data, a.bootstrap))

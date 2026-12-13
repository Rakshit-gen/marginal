"""PySpark + Delta feature pipeline.

Raw parquet lands in bronze Delta tables. Features are computed for a spine of
(key, user_id, as_of) rows using only events strictly before as_of, so a row
built for an offer shown on 3 Sep never sees a transaction from 4 Sep. The
same function builds training rows (one per logged impression) and the
scoring snapshot (one per user at the end of the history window).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from marginal.models import APPLY_LAG_DAYS, FEATURES, HISTORY
from marginal.sim import PRODUCTS, Config

SIM_START = Config().start.strftime("%Y-%m-%d %H:%M:%S")

BRONZE = ["users", "transactions", "sessions", "balances", "bureau", "impressions"]


def spark_session(app: str = "marginal", packages: list[str] | None = None) -> SparkSession:
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.driver.memory", "4g")
        .config("spark.ui.enabled", "false")
    )
    spark = configure_spark_with_delta_pip(builder, extra_packages=packages or []).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_bronze(spark: SparkSession, data: Path) -> dict[str, DataFrame]:
    """Copy raw parquet into Delta once, then read every table back from Delta."""
    tables = {}
    for name in BRONZE:
        path = str(data / "bronze" / name)
        if not (data / "bronze" / name / "_delta_log").exists():
            spark.read.parquet(str(data / "raw" / f"{name}.parquet")).write.format("delta").mode("overwrite").save(path)
        tables[name] = spark.read.format("delta").load(path)
    return tables


def _window(events: DataFrame, spine: DataFrame, ts_col: str, days: int) -> DataFrame:
    """Events for each spine row in [as_of - days, as_of)."""
    return events.alias("e").join(spine.alias("s"), "user_id").where(
        (F.col(f"e.{ts_col}") < F.col("s.as_of")) & (F.col(f"e.{ts_col}") >= F.col("s.as_of") - F.expr(f"INTERVAL {days} DAYS"))
    )


def offer_history(impressions: DataFrame, spine: DataFrame) -> DataFrame:
    # Offer history from the platform's own log: fatigue, past rejections, and how
    # the user responded to earlier offers, per product and with or without an
    # incentive. Response type is the largest thing the other features cannot
    # see, and past responses are the only real evidence of it. An application
    # counts once it is APPLY_LAG_DAYS old; a rejection once the lender's
    # decision is visible at as_of.
    imp = impressions.select("user_id", F.col("ts").alias("imp_ts"), "product", "arm", "applied", "approved", "decision_ts")
    prev = imp.join(spine, "user_id").where(F.col("imp_ts") < F.col("as_of"))
    old = F.col("imp_ts") < F.col("as_of") - F.expr(f"INTERVAL {APPLY_LAG_DAYS} DAYS")
    seen_app = F.col("applied") & old
    inc = F.col("arm") != "none"
    hist = []
    for p in PRODUCTS:
        is_p = F.col("product") == p
        hist += [
            F.sum(is_p.cast("int")).alias(f"hist_offers_{p}"),
            F.sum((is_p & seen_app).cast("int")).alias(f"hist_applied_{p}"),
            F.sum((is_p & inc).cast("int")).alias(f"hist_inc_offers_{p}"),
            F.sum((is_p & inc & seen_app).cast("int")).alias(f"hist_inc_applied_{p}"),
        ]
    return prev.groupBy("key").agg(
        F.min(F.datediff(F.col("as_of"), F.col("imp_ts"))).alias("days_since_offer"),
        F.count("*").alias("offers_seen"),
        F.sum((F.col("applied") & ~F.col("approved") & (F.col("decision_ts") < F.col("as_of"))).cast("int")).alias("rejections_seen"),
        # rates only over offers old enough for an application to show
        F.avg(F.when(inc & old, F.col("applied").cast("double"))).alias("hist_inc_apply_rate"),
        F.avg(F.when(~inc & old, F.col("applied").cast("double"))).alias("hist_none_apply_rate"),
        *hist,
    )



def build_features(t: dict[str, DataFrame], spine: DataFrame) -> DataFrame:
    """spine columns: key, user_id, as_of. Returns one feature row per key."""
    tx = _window(t["transactions"], spine, "ts", 90)
    out_tx = ~F.col("category").isin("salary")
    d30 = F.col("ts") >= F.col("as_of") - F.expr("INTERVAL 30 DAYS")
    tx_f = tx.groupBy("key").agg(
        F.sum(F.when(out_tx & d30, 1).otherwise(0)).alias("txn_cnt_30d"),
        F.sum(F.when(out_tx, 1).otherwise(0)).alias("txn_cnt_90d"),
        F.sum(F.when(out_tx & ~F.col("failed"), F.col("amount")).otherwise(0.0)).alias("spend_90d"),
        F.avg(F.when(out_tx, F.col("failed").cast("double"))).alias("failed_rate_90d"),
        F.avg(F.when(out_tx, (F.col("category") == "gold").cast("double"))).alias("gold_share_90d"),
        F.avg(F.when(out_tx, (F.col("category") == "bills").cast("double"))).alias("bills_share_90d"),
        F.max((F.col("category") == "emi").cast("int")).alias("has_emi_90d"),
        F.avg(F.when(F.col("category") == "salary", F.col("amount"))).alias("salary_avg_90d"),
        F.min(F.datediff(F.col("as_of"), F.col("ts"))).alias("days_since_txn"),
    )

    se = _window(t["sessions"], spine, "ts", 90)
    se_f = se.groupBy("key").agg(
        F.sum(F.when(F.col("ts") >= F.col("as_of") - F.expr("INTERVAL 30 DAYS"), 1).otherwise(0)).alias("sessions_30d"),
        F.count("*").alias("sessions_90d"),
        F.sum((F.col("event") == "points_redeem").cast("int")).alias("redeems_90d"),
        F.avg("duration_s").alias("session_dur_avg"),
        F.min(F.datediff(F.col("as_of"), F.col("ts"))).alias("days_since_session"),
    )

    bal = t["balances"].alias("b").join(spine.alias("s"), "user_id").where(F.col("b.month_end") < F.col("s.as_of"))
    bal_f = bal.groupBy("key").agg(
        F.max_by("avg_balance", "month_end").alias("balance_last"),
        F.min("avg_balance").alias("balance_min"),
        F.avg("avg_balance").alias("balance_avg"),
    )

    bur = t["bureau"].alias("b").join(spine.alias("s"), "user_id").where(F.col("b.pulled_at") <= F.col("s.as_of"))
    bur_f = bur.groupBy("key").agg(F.max_by("score", "pulled_at").alias("bureau_score"))

    prev_f = offer_history(t["impressions"], spine)

    users = t["users"]
    feats = (
        spine.join(users, "user_id", "left")
        .join(tx_f, "key", "left")
        .join(se_f, "key", "left")
        .join(bal_f, "key", "left")
        .join(bur_f, "key", "left")
        .join(prev_f, "key", "left")
    )
    zero_fill = ["txn_cnt_30d", "txn_cnt_90d", "spend_90d", "has_emi_90d", "sessions_30d", "sessions_90d", "redeems_90d",
                 "offers_seen", "rejections_seen", *HISTORY]
    feats = feats.fillna(0, subset=zero_fill)
    # install age is static on the profile as of the simulation start; move it to as_of
    start = F.lit(SIM_START).cast("timestamp")
    feats = feats.withColumn("install_age_days", F.col("install_age_days") + F.datediff(F.col("as_of"), start))
    feats = (
        feats.withColumn("thin_file", F.col("bureau_score").isNull().cast("int"))
        .withColumn("aa_consent", F.col("balance_last").isNotNull().cast("int"))
        .withColumn("income_proxy", F.coalesce(F.col("salary_avg_90d"), F.col("declared_income")))
        .withColumn("balance_to_income", F.col("balance_avg") / F.col("income_proxy"))
        .withColumn("spend_to_income", F.col("spend_90d") / (3 * F.col("income_proxy")))
        .withColumn("products_held", sum(F.col(f"holds_{p}").cast("int") for p in PRODUCTS))
    )
    for p in PRODUCTS:
        feats = feats.withColumn(f"holds_{p}", F.col(f"holds_{p}").cast("int"))
    return feats.withColumn("salaried", F.col("salaried").cast("int"))




def run(data: Path, spark: SparkSession | None = None) -> dict:
    """Build gold feature tables for training and scoring, write them to Delta and parquet."""
    spark = spark or spark_session()
    t = load_bronze(spark, data)
    imp = t["impressions"]
    train_spine = imp.select(F.col("impression_id").alias("key"), "user_id", F.col("ts").alias("as_of"))
    end = imp.agg(F.max("ts")).first()[0]
    score_spine = t["users"].select(F.col("user_id").alias("key"), "user_id").withColumn(
        "as_of", F.lit(end) + F.expr("INTERVAL 1 DAYS")
    )
    stats = {}
    for name, spine in [("train_features", train_spine), ("score_features", score_spine)]:
        feats = build_features(t, spine).select("key", "user_id", "as_of", *FEATURES)
        path = str(data / "gold" / name)
        feats.write.format("delta").mode("overwrite").save(path)
        pdf = spark.read.format("delta").load(path).toPandas().sort_values("key").reset_index(drop=True)
        pdf.to_parquet(data / "gold" / f"{name}.parquet", index=False)
        stats[name] = len(pdf)
    return stats


def load(data: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(data / "gold" / f"{name}.parquet")

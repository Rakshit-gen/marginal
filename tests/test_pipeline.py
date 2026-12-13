"""Point-in-time correctness of the Spark feature join. Needs Java."""

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from marginal import pipeline  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = pipeline.spark_session("test")
    yield s
    s.stop()


def test_features_only_see_the_past(spark):
    ts = pd.Timestamp("2026-08-01")
    tx = pd.DataFrame({"user_id": [1, 1, 1], "ts": [ts - pd.Timedelta(days=5), ts, ts + pd.Timedelta(days=1)],
                       "amount": [100.0, 1e6, 1e6], "category": ["shopping"] * 3, "status": ["ok"] * 3})
    w = pipeline._window(spark.createDataFrame(tx), spark.createDataFrame(pd.DataFrame({"key": [0], "user_id": [1], "as_of": [ts]})),
                         "ts", 30)
    assert w.count() == 1  # the event at as_of and the one after are excluded
    assert w.collect()[0]["amount"] == 100.0


def test_offer_history_counts_only_visible_responses(spark):
    as_of = pd.Timestamp("2026-08-01")
    imps = pd.DataFrame({
        "user_id": [1, 1, 1, 1],
        "ts": [as_of - pd.Timedelta(days=20), as_of - pd.Timedelta(days=10), as_of - pd.Timedelta(days=1), as_of],
        "product": ["credit_card", "credit_card", "credit_card", "credit_card"],
        "arm": ["cashback", "none", "cashback", "cashback"],
        "applied": [True, False, True, True],
        "approved": [False, False, True, True],
        "decision_ts": [as_of - pd.Timedelta(days=15), as_of, as_of + pd.Timedelta(days=3), as_of + pd.Timedelta(days=3)],
    })
    spine = pd.DataFrame({"key": [0], "user_id": [1], "as_of": [as_of]})
    r = pipeline.offer_history(spark.createDataFrame(imps), spark.createDataFrame(spine)).collect()[0]
    assert r["offers_seen"] == 3  # the offer at as_of is not history
    assert r["hist_offers_credit_card"] == 3 and r["hist_inc_offers_credit_card"] == 2
    assert r["hist_applied_credit_card"] == 1  # the application one day ago is not visible yet
    assert r["hist_inc_applied_credit_card"] == 1
    assert r["rejections_seen"] == 1
    assert r["hist_inc_apply_rate"] == 1.0  # yesterday's offer has no visible outcome yet, so it is left out
    assert r["hist_none_apply_rate"] == 0.0

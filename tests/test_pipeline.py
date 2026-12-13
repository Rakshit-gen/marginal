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

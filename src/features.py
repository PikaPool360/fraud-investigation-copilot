"""Feature engineering.

Most behavioural features are computed in SQL with window functions
(velocity, rolling averages, first-time device/merchant/city), which is how
this is often done on a bank's data warehouse. Pandas adds the rest.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from . import config as cfg

FEATURE_SQL = """
WITH t AS (
    SELECT tx.*,
           c.home_city,
           c.home_country,
           CAST(strftime('%s', tx.ts) AS INTEGER) AS epoch
    FROM transactions tx
    JOIN customers c USING (customer_id)
)
SELECT
    t.*,
    -- velocity: how many payments / how much money in the recent past
    COUNT(*)    OVER (PARTITION BY customer_id ORDER BY epoch
                      RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW)  AS txn_count_1h,
    SUM(amount) OVER (PARTITION BY customer_id ORDER BY epoch
                      RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) AS amount_sum_24h,
    -- baseline: the customer's average over their previous 30 payments
    AVG(amount) OVER (PARTITION BY customer_id ORDER BY epoch
                      ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING)     AS avg_amount_prev30,
    LAG(epoch) OVER w AS prev_epoch,
    LAG(city)  OVER w AS prev_city,
    ROW_NUMBER() OVER w AS customer_txn_seq,
    -- first time this customer has used this device / merchant / city?
    ROW_NUMBER() OVER (PARTITION BY customer_id, device_id ORDER BY epoch) AS device_seq,
    ROW_NUMBER() OVER (PARTITION BY customer_id, merchant  ORDER BY epoch) AS merchant_seq,
    ROW_NUMBER() OVER (PARTITION BY customer_id, city      ORDER BY epoch) AS city_seq
FROM t
WINDOW w AS (PARTITION BY customer_id ORDER BY epoch)
ORDER BY epoch
"""

CHANNELS = ["card_present", "online", "upi"]

FEATURE_COLUMNS = [
    "log_amount", "amount_ratio", "txn_count_1h", "sum_24h_ratio",
    "log_minutes_since_prev", "travel_speed_kmh", "is_new_device", "is_new_merchant",
    "is_new_city", "is_foreign", "is_night", "hour", "is_high_risk_category",
] + [f"channel_{c}" for c in CHANNELS]


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def build_features(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql(FEATURE_SQL, conn, parse_dates=["ts"])
    first_seen = df.customer_txn_seq > 1  # the very first payment can't be "new"

    df["log_amount"] = np.log1p(df.amount)
    baseline = df.avg_amount_prev30.fillna(df.amount)
    df["amount_ratio"] = df.amount / baseline
    df["sum_24h_ratio"] = df.amount_sum_24h / baseline

    minutes = (df.epoch - df.prev_epoch) / 60
    df["minutes_since_prev"] = minutes
    df["log_minutes_since_prev"] = np.log1p(minutes.fillna(60 * 24 * 7))

    lat = df.city.map(lambda c: cfg.CITIES[c][0])
    lon = df.city.map(lambda c: cfg.CITIES[c][1])
    prev_lat = df.prev_city.map(lambda c: cfg.CITIES[c][0] if isinstance(c, str) else np.nan)
    prev_lon = df.prev_city.map(lambda c: cfg.CITIES[c][1] if isinstance(c, str) else np.nan)
    df["distance_from_prev_km"] = _haversine_km(prev_lat, prev_lon, lat, lon).fillna(0)
    hours = (minutes / 60).clip(lower=0.05)  # avoid divide-by-zero for same-minute payments
    df["travel_speed_kmh"] = (df.distance_from_prev_km / hours).fillna(0)

    df["is_new_device"] = ((df.device_seq == 1) & first_seen
                           & (df.device_id != cfg.CARD_PRESENT_DEVICE)).astype(int)
    df["is_new_merchant"] = ((df.merchant_seq == 1) & first_seen).astype(int)
    df["is_new_city"] = ((df.city_seq == 1) & first_seen).astype(int)
    df["is_foreign"] = (df.country != df.home_country).astype(int)
    df["hour"] = df.ts.dt.hour
    df["is_night"] = df.hour.between(0, 5).astype(int)
    df["is_high_risk_category"] = df.category.isin(cfg.HIGH_RISK_CATEGORIES).astype(int)
    for c in CHANNELS:
        df[f"channel_{c}"] = (df.channel == c).astype(int)

    start = pd.Timestamp(cfg.START_DATE)
    df["day"] = (df.ts - start).dt.days
    return df

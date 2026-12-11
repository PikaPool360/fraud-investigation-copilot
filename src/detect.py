"""Fraud detection: transparent rules + a gradient-boosted ML model.

Rules catch well-known patterns and are easy to explain to auditors.
The ML model scores every payment from 0 to 1 and catches combinations
that no single rule covers. Flagged payments from the same customer
within 24 hours are grouped into one *case* for an analyst to review.
"""
from __future__ import annotations

import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)

from . import config as cfg
from .features import FEATURE_COLUMNS

# rule id -> (description shown to analysts, condition)
RULES = {
    "VELOCITY": ("5 or more payments within one hour",
                 lambda d: d.txn_count_1h >= 5),
    "NEW_DEVICE_HIGH_VALUE": ("Large payment (5x+ usual) from a device never seen before",
                              lambda d: (d.is_new_device == 1) & (d.amount_ratio >= 5)),
    "IMPOSSIBLE_TRAVEL": ("Two locations too far apart for the time between payments",
                          lambda d: d.travel_speed_kmh >= 800),
    "NIGHT_HIGH_RISK": ("High-risk merchant category between midnight and 6 am",
                        lambda d: (d.is_night == 1) & (d.is_high_risk_category == 1)),
    "AMOUNT_SPIKE": ("Amount 10x+ the customer's recent average",
                     lambda d: d.amount_ratio >= 10),
}
# Rules strong enough to raise an alert even when the model score is low.
# (VELOCITY is not one: bill-splitting on UPI triggers it all the time.)
CRITICAL_RULES = {"IMPOSSIBLE_TRAVEL"}


def apply_rules(df: pd.DataFrame) -> pd.Series:
    hits = pd.DataFrame({rule: cond(df) for rule, (_, cond) in RULES.items()})
    return hits.apply(lambda row: ",".join(r for r, hit in row.items() if hit), axis=1)


def _new_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        # No class re-weighting: it would squash scores towards 1 and make them
        # useless for ranking. The threshold (picked on validation data) handles imbalance.
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
        random_state=cfg.SEED,
    )


def _scores(y_true, y_pred) -> dict:
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "alerts": int(np.sum(y_pred)),
    }


def train_and_score(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Time-based split, like production: the model only ever sees the past.

    days  0-44  train      - fit the model
    days 45-59  validation - choose the alert threshold
    days 60-89  test       - report performance (never touched before)
    """
    X, y = df[FEATURE_COLUMNS], df.is_fraud
    train = df.day < cfg.VALIDATION_START_DAY
    val = (df.day >= cfg.VALIDATION_START_DAY) & (df.day < cfg.TEST_START_DAY)
    test = df.day >= cfg.TEST_START_DAY

    # 1. Fit on the training window.
    model = _new_model().fit(X[train], y[train])

    # 2. Pick the threshold that maximises F1 on the validation window.
    p, r, t = precision_recall_curve(y[val], model.predict_proba(X[val])[:, 1])
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    threshold = float(t[np.argmax(f1[:-1])])

    # 3. Score every payment with the same model.
    df = df.copy()
    df["risk_score"] = model.predict_proba(X)[:, 1]
    df["rules_triggered"] = apply_rules(df)

    # 4. Evaluate on the unseen test period.
    yt = y[test]
    score_t = df.risk_score[test]
    rules_t = df.rules_triggered[test]
    model_alert = score_t >= threshold
    rule_alert = rules_t != ""
    critical = rules_t.apply(lambda s: bool(set(s.split(",")) & CRITICAL_RULES))
    combined = model_alert | critical

    pp, rr, _ = precision_recall_curve(yt, score_t)
    idx = np.linspace(0, len(pp) - 1, min(150, len(pp))).astype(int)

    sample = df[test].sample(min(15_000, int(test.sum())), random_state=cfg.SEED)
    imp = permutation_importance(model, sample[FEATURE_COLUMNS], sample.is_fraud,
                                 scoring="average_precision", n_repeats=5, random_state=cfg.SEED)

    metrics = {
        "threshold": threshold,
        "train_rows": int(train.sum()), "validation_rows": int(val.sum()), "test_rows": int(test.sum()),
        "test_fraud_rows": int(yt.sum()),
        "pr_auc": round(float(average_precision_score(yt, score_t)), 3),
        "comparison": {
            "Rules only": _scores(yt, rule_alert),
            "ML model only": _scores(yt, model_alert),
            "Model + critical rules (used for alerts)": _scores(yt, combined),
        },
        "pr_curve": {"precision": pp[idx].round(4).tolist(), "recall": rr[idx].round(4).tolist()},
        "feature_importance": dict(sorted(
            zip(FEATURE_COLUMNS, imp.importances_mean.round(4).tolist()),
            key=lambda kv: -kv[1])),
        "rules": {k: v[0] for k, v in RULES.items()},
    }
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURE_COLUMNS}, cfg.MODEL_PATH)
    cfg.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return df, metrics


def build_cases(df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group flagged test-period payments into cases (same customer, within 24h)."""
    test = df[df.day >= cfg.TEST_START_DAY]
    critical = test.rules_triggered.apply(lambda s: bool(set(s.split(",")) & CRITICAL_RULES))
    alerts = test[(test.risk_score >= threshold) | critical].sort_values(["customer_id", "ts"]).copy()

    case_ids, current, case_start, last_cust = [], 0, None, None
    for cust, ts in zip(alerts.customer_id, alerts.ts):
        if cust != last_cust or ts - case_start > pd.Timedelta(hours=24):
            current += 1
            case_start, last_cust = ts, cust
        case_ids.append(f"CASE-{current:04d}")
    alerts["case_id"] = case_ids

    cases = alerts.groupby("case_id").agg(
        customer_id=("customer_id", "first"),
        opened_at=("ts", "min"),
        last_alert_at=("ts", "max"),
        n_alerts=("txn_id", "count"),
        max_risk_score=("risk_score", "max"),
        total_amount=("amount", "sum"),
        rules=("rules_triggered", lambda s: ",".join(sorted({r for x in s for r in x.split(",") if r}))),
        ground_truth_fraud=("is_fraud", "max"),
        fraud_type=("fraud_type", lambda s: next((x for x in s if isinstance(x, str)), None)),
    ).reset_index()
    cases["priority"] = pd.cut(cases.max_risk_score, [-1, 0.5, 0.8, 0.95, 1.01],
                               labels=["low", "medium", "high", "critical"]).astype(str)
    cases["status"] = "open"
    return cases, alerts[["txn_id", "case_id", "risk_score", "rules_triggered"]]


def save(conn: sqlite3.Connection, scored: pd.DataFrame, cases: pd.DataFrame, alerts: pd.DataFrame):
    cols = ["txn_id", "customer_id", "ts", "amount", "merchant", "category", "channel", "city",
            "country", "device_id", "is_fraud", "fraud_type", "day", "risk_score", "rules_triggered",
            "amount_ratio", "txn_count_1h", "minutes_since_prev", "distance_from_prev_km",
            "travel_speed_kmh", "is_new_device", "is_new_merchant", "is_new_city", "is_foreign",
            "is_night", "is_high_risk_category", "avg_amount_prev30"]
    out = scored[cols].copy()
    out["ts"] = out.ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_sql("scored_transactions", conn, index=False, if_exists="replace")
    c = cases.copy()
    for col in ("opened_at", "last_alert_at"):
        c[col] = c[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    c.to_sql("cases", conn, index=False, if_exists="replace")
    alerts.to_sql("alerts", conn, index=False, if_exists="replace")
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_scored_cust_ts ON scored_transactions(customer_id, ts);
        CREATE INDEX IF NOT EXISTS idx_alerts_case ON alerts(case_id);
        DROP TABLE IF EXISTS ai_summaries;
        CREATE TABLE ai_summaries (
            case_id TEXT, created_at TEXT, source TEXT, model TEXT, summary_json TEXT);
        DROP TABLE IF EXISTS decisions;
        CREATE TABLE decisions (
            case_id TEXT, decision TEXT, analyst_note TEXT, ai_assessment TEXT, decided_at TEXT);
    """)

"""The GenAI part: Claude drafts an investigation summary for a fraud case.

Design choices worth explaining in an interview:
* Claude never sees names - only pseudonymous ids and behavioural facts.
* Claude gets structured evidence (JSON), not raw database access.
* The output is forced into a fixed JSON schema, so the UI can render it
  and it can be stored and audited.
* Claude recommends; the human analyst decides. Every decision is logged
  next to what the AI said.
* If the API is unavailable, a rule-based template summary is used instead,
  so the investigation workflow never breaks.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import anthropic
import pandas as pd
from dotenv import load_dotenv

from . import config as cfg
from .detect import RULES

load_dotenv(cfg.ROOT / ".env")

SYSTEM_PROMPT = """You are a fraud investigation assistant at a retail bank in India. \
A human fraud analyst is reviewing an alert case raised by the bank's detection system \
(a machine-learning risk score plus rules). Your job is to save the analyst time by \
writing a clear, evidence-based case summary.

Guidelines:
- Base every statement only on the evidence provided. Cite concrete values: amounts in INR, \
times, cities, devices, merchant categories, and how they compare with the customer's baseline.
- Weigh innocent explanations seriously (travel, a new phone, a planned big purchase, \
splitting a bill) and say what would confirm or rule them out. Detection systems produce \
false positives, and wrongly blocking a genuine customer has a real cost.
- You do not make the final decision; the analyst does. Phrase actions as recommendations.
- Customer data is pseudonymised. Do not speculate about who the customer is.
- Be concise: the analyst handles many cases a day."""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "assessment": {"type": "string",
                       "enum": ["likely_fraud", "needs_more_information", "likely_legitimate"]},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "fraud_pattern": {"type": "string", "enum": [
            "card_testing", "account_takeover", "card_cloning_impossible_travel",
            "high_value_spree", "unusual_but_explainable", "other"]},
        "summary": {"type": "string", "description": "3-5 sentence narrative of what happened."},
        "key_evidence": {"type": "array", "items": {"type": "string"}},
        "innocent_explanations": {"type": "array", "items": {"type": "string"}},
        "recommended_actions": {"type": "array", "items": {"type": "string"}},
        "questions_for_customer": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["assessment", "risk_level", "fraud_pattern", "summary", "key_evidence",
                 "innocent_explanations", "recommended_actions", "questions_for_customer",
                 "confidence"],
    "additionalProperties": False,
}

_TXN_FIELDS = ["txn_id", "ts", "amount", "merchant", "category", "channel", "city", "country"]


def _mask_device(device_id: str) -> str:
    if device_id == cfg.CARD_PRESENT_DEVICE:
        return "physical card"
    return f"device ...{device_id[-4:]}"


def build_case_evidence(conn: sqlite3.Connection, case_id: str) -> dict:
    """Collect everything an analyst (or Claude) needs to judge a case."""
    case = pd.read_sql("SELECT * FROM cases WHERE case_id = ?", conn, params=[case_id]).iloc[0]
    cust = pd.read_sql("SELECT customer_id, age, home_city, account_open_date FROM customers "
                       "WHERE customer_id = ?", conn, params=[case.customer_id]).iloc[0]
    history = pd.read_sql("SELECT * FROM scored_transactions WHERE customer_id = ? ORDER BY ts",
                          conn, params=[case.customer_id], parse_dates=["ts"])
    flagged_ids = set(pd.read_sql("SELECT txn_id FROM alerts WHERE case_id = ?", conn,
                                  params=[case_id]).txn_id)
    opened = pd.Timestamp(case.opened_at)
    last = pd.Timestamp(case.last_alert_at)

    # Baseline: the 30 days before the case opened.
    base = history[(history.ts < opened) & (history.ts >= opened - pd.Timedelta(days=30))]
    devices = base.device_id[base.device_id != cfg.CARD_PRESENT_DEVICE]
    baseline = {
        "payments_last_30_days": int(len(base)),
        "median_amount_inr": round(float(base.amount.median()), 2) if len(base) else None,
        "p95_amount_inr": round(float(base.amount.quantile(0.95)), 2) if len(base) else None,
        "usual_categories": base.category.value_counts().head(4).index.tolist(),
        "usual_channels": base.channel.value_counts().head(3).index.tolist(),
        "cities_used": base.city.value_counts().index.tolist(),
        "known_devices": sorted({_mask_device(d) for d in devices}),
        "night_payments_share": round(float(base.is_night.mean()), 3) if len(base) else None,
    }

    def describe(row) -> dict:
        d = {k: getattr(row, k) for k in _TXN_FIELDS}
        d["ts"] = row.ts.strftime("%Y-%m-%d %H:%M")
        d["amount"] = round(float(row.amount), 2)
        d["device"] = _mask_device(row.device_id)
        d["flagged"] = row.txn_id in flagged_ids
        if d["flagged"]:
            d["risk_score"] = round(float(row.risk_score), 3)
            d["rules"] = [r for r in row.rules_triggered.split(",") if r]
            d["signals"] = {
                "amount_vs_recent_avg": round(float(row.amount_ratio), 2),
                "payments_in_last_hour": int(row.txn_count_1h),
                "minutes_since_previous_payment": None if pd.isna(row.minutes_since_prev)
                else round(float(row.minutes_since_prev), 1),
                "km_from_previous_payment": round(float(row.distance_from_prev_km)),
                "implied_travel_speed_kmh": round(float(row.travel_speed_kmh)),
                "first_time_device": bool(row.is_new_device),
                "first_time_merchant": bool(row.is_new_merchant),
                "first_time_city": bool(row.is_new_city),
                "outside_india": bool(row.is_foreign),
            }
        return d

    window = history[(history.ts >= opened - pd.Timedelta(hours=48)) &
                     (history.ts <= last + pd.Timedelta(hours=6))]
    if len(window) > 40:  # keep every flagged payment, trim quiet context
        window = pd.concat([window[window.txn_id.isin(flagged_ids)],
                            window[~window.txn_id.isin(flagged_ids)].tail(40)]).sort_values("ts")

    return {
        "case_id": case_id,
        "customer": {
            "customer_ref": cust.customer_id,
            "age": int(cust.age),
            "home_city": cust.home_city,
            "customer_since": cust.account_open_date,
        },
        "case_overview": {
            "opened_at": case.opened_at, "last_alert_at": case.last_alert_at,
            "flagged_payments": int(case.n_alerts),
            "flagged_amount_inr": round(float(case.total_amount), 2),
            "max_model_risk_score": round(float(case.max_risk_score), 3),
            "rules_fired": {r: RULES[r][0] for r in case.rules.split(",") if r},
        },
        "baseline_behaviour": baseline,
        "timeline": [describe(r) for r in window.itertuples(index=False)],
    }


def _template_summary(evidence: dict) -> dict:
    """Rule-based fallback used when Claude is unavailable."""
    ov = evidence["case_overview"]
    flagged = [t for t in evidence["timeline"] if t["flagged"]]
    score = ov["max_model_risk_score"]
    evidence_lines = [f"Rule fired: {desc}" for desc in ov["rules_fired"].values()]
    for t in flagged[:5]:
        s = t["signals"]
        evidence_lines.append(
            f"{t['ts']}: INR {t['amount']:,.0f} at {t['merchant']} ({t['category']}, {t['city']}), "
            f"{s['amount_vs_recent_avg']}x recent average, score {t['risk_score']}")
    return {
        "assessment": "likely_fraud" if score >= 0.9 else "needs_more_information",
        "risk_level": "critical" if score >= 0.95 else "high" if score >= 0.8 else "medium",
        "fraud_pattern": "other",
        "summary": (f"{ov['flagged_payments']} payment(s) totalling INR {ov['flagged_amount_inr']:,.0f} "
                    f"were flagged between {ov['opened_at']} and {ov['last_alert_at']}. "
                    f"Highest model risk score: {score}. This is an automatic template summary; "
                    f"connect the Claude API for a full AI analysis."),
        "key_evidence": evidence_lines,
        "innocent_explanations": [],
        "recommended_actions": ["Review the timeline manually", "Contact the customer to verify"],
        "questions_for_customer": [],
        "confidence": "low",
    }


def generate_summary(evidence: dict) -> dict:
    """Ask Claude for a structured investigation summary.

    Returns {"summary": {...}, "source": "claude" | "template", "model": str, "note": str}.
    """
    try:
        client = anthropic.Anthropic()
        response = client.beta.messages.create(
            model=cfg.CLAUDE_MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": SUMMARY_SCHEMA},
            },
            # If Claude's safety classifiers decline, retry automatically on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{
                "role": "user",
                "content": "Here is the evidence for an alert case:\n<case_evidence>\n"
                           f"{json.dumps(evidence, indent=1, default=str)}\n</case_evidence>\n\n"
                           "Write the investigation summary for the analyst.",
            }],
        )
        if response.stop_reason == "refusal":
            note = "Claude declined this request"
        elif response.stop_reason == "max_tokens":
            note = "Claude's response was cut off"
        else:
            text = next(b.text for b in response.content if b.type == "text")
            return {"summary": json.loads(text), "source": "claude",
                    "model": response.model, "note": ""}
    except anthropic.AuthenticationError:
        note = "Claude API key missing or invalid - see README"
    except anthropic.RateLimitError:
        note = "Claude API rate limit reached - try again shortly"
    except anthropic.APIConnectionError:
        note = "Could not reach the Claude API - check your internet connection"
    except anthropic.APIStatusError as e:
        note = f"Claude API error ({e.status_code}): {e.message}"
    except TypeError:  # raised by the SDK when no credentials are configured at all
        note = "Claude API not configured - add ANTHROPIC_API_KEY to a .env file (see README)"
    return {"summary": _template_summary(evidence), "source": "template", "model": "", "note": note}


def save_summary(conn: sqlite3.Connection, case_id: str, result: dict):
    conn.execute("INSERT INTO ai_summaries VALUES (?, ?, ?, ?, ?)",
                 (case_id, datetime.now().isoformat(timespec="seconds"), result["source"],
                  result["model"], json.dumps(result["summary"])))
    conn.commit()


def latest_summary(conn: sqlite3.Connection, case_id: str) -> dict | None:
    row = conn.execute("SELECT source, model, summary_json, created_at FROM ai_summaries "
                       "WHERE case_id = ? ORDER BY created_at DESC LIMIT 1", (case_id,)).fetchone()
    if not row:
        return None
    return {"source": row[0], "model": row[1], "summary": json.loads(row[2]), "created_at": row[3]}


def record_decision(conn: sqlite3.Connection, case_id: str, decision: str, note: str):
    """Audit trail: what the analyst decided, next to what the AI suggested."""
    ai = latest_summary(conn, case_id)
    conn.execute("INSERT INTO decisions VALUES (?, ?, ?, ?, ?)",
                 (case_id, decision, note, ai["summary"]["assessment"] if ai else None,
                  datetime.now().isoformat(timespec="seconds")))
    conn.execute("UPDATE cases SET status = ? WHERE case_id = ?", (decision, case_id))
    conn.commit()

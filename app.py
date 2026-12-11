"""Fraud Investigation Copilot - analyst dashboard.

Run:  streamlit run app.py
"""
import json
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st

from src import config as cfg
from src.copilot import (build_case_evidence, generate_summary, latest_summary,
                         record_decision, save_summary)
from src.detect import RULES

st.set_page_config(page_title="Fraud Investigation Copilot", page_icon="🛡️", layout="wide")

PAGES = ["Alert queue", "Investigate case", "Model performance", "How it works"]
PRIORITY_ICON = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "⚪"}
ASSESSMENT_LABEL = {
    "likely_fraud": "🔴 Likely fraud",
    "needs_more_information": "🟡 Needs more information",
    "likely_legitimate": "🟢 Likely legitimate",
}
DECISIONS = {
    "confirmed_fraud": "Confirm fraud - block card and refund customer",
    "false_positive": "False positive - close case",
    "escalated": "Escalate - contact customer / senior review",
}

if not cfg.DB_PATH.exists():
    st.error("No data yet. Run the pipeline first:  `python -m src.pipeline`")
    st.stop()

conn = sqlite3.connect(cfg.DB_PATH, check_same_thread=False)
st.session_state.setdefault("page", PAGES[0])


def go_to_case(case_id: str):
    st.session_state.case_id = case_id
    st.session_state.page = "Investigate case"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛡️ Fraud Copilot")
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    show_truth = st.toggle("Show ground truth (demo only)", value=False,
                           help="The data is synthetic, so we know which cases are really fraud. "
                                "A real analyst would never see this.")
    st.caption("All customers and payments are synthetic. Amounts in INR.")

cases = pd.read_sql("SELECT * FROM cases ORDER BY max_risk_score DESC", conn)


# ---------------------------------------------------------------- alert queue
def page_queue():
    st.header("Alert queue")
    st.caption("Payments flagged by the ML model and rules, grouped into cases "
               "(same customer, within 24 hours). Highest risk first.")

    open_cases = cases[cases.status == "open"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open cases", len(open_cases))
    c2.metric("Critical / high", int(open_cases.priority.isin(["critical", "high"]).sum()))
    c3.metric("Amount at risk (open)", f"₹{open_cases.total_amount.sum():,.0f}")
    c4.metric("Cases decided", int((cases.status != "open").sum()))

    f1, f2 = st.columns(2)
    statuses = f1.multiselect("Status", sorted(cases.status.unique()), default=["open"])
    priorities = f2.multiselect("Priority", ["critical", "high", "medium", "low"],
                                default=["critical", "high", "medium", "low"])
    view = cases[cases.status.isin(statuses) & cases.priority.isin(priorities)].copy()
    view["priority"] = view.priority.map(lambda p: f"{PRIORITY_ICON[p]} {p}")
    cols = ["case_id", "priority", "customer_id", "opened_at", "n_alerts", "total_amount",
            "max_risk_score", "rules", "status"]
    if show_truth:
        cols += ["ground_truth_fraud", "fraud_type"]

    event = st.dataframe(
        view[cols], hide_index=True, width="stretch",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "total_amount": st.column_config.NumberColumn("amount (₹)", format="%.0f"),
            "max_risk_score": st.column_config.ProgressColumn("risk score", min_value=0, max_value=1,
                                                              format="%.2f"),
            "n_alerts": "flagged payments",
        },
    )
    rows = event.selection.rows
    if rows:
        case_id = view.iloc[rows[0]].case_id
        st.button(f"Investigate {case_id} →", type="primary", on_click=go_to_case, args=(case_id,))
    else:
        st.info("Select a row to investigate a case.")


# ---------------------------------------------------------------- investigate
def render_summary(result: dict):
    s = result["summary"]
    if result["source"] == "claude":
        st.caption(f"Drafted by {result['model']} · {result.get('created_at', 'just now')} · "
                   "AI-generated, verify before acting")
    else:
        st.warning("Template summary (Claude not used). " + result.get("note", ""))
    a, b, c = st.columns(3)
    a.markdown(f"**Assessment**  \n{ASSESSMENT_LABEL[s['assessment']]}")
    b.markdown(f"**Risk / pattern**  \n{s['risk_level']} · {s['fraud_pattern'].replace('_', ' ')}")
    c.markdown(f"**Confidence**  \n{s['confidence']}")
    st.write(s["summary"])
    for title, key in [("Key evidence", "key_evidence"),
                       ("Possible innocent explanations", "innocent_explanations"),
                       ("Recommended actions", "recommended_actions"),
                       ("Questions to ask the customer", "questions_for_customer")]:
        if s[key]:
            st.markdown(f"**{title}**")
            st.markdown("\n".join(f"- {item}" for item in s[key]))


def page_investigate():
    st.header("Investigate case")
    ids = cases.case_id.tolist()
    default = ids.index(st.session_state.get("case_id", ids[0])) if ids else 0
    case_id = st.selectbox("Case", ids, index=default,
                           format_func=lambda c: f"{c} · {cases.set_index('case_id').loc[c, 'priority']}")
    st.session_state.case_id = case_id
    case = cases.set_index("case_id").loc[case_id]
    evidence = build_case_evidence(conn, case_id)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Priority", f"{PRIORITY_ICON[case.priority]} {case.priority}")
    c2.metric("Flagged payments", int(case.n_alerts))
    c3.metric("Flagged amount", f"₹{case.total_amount:,.0f}")
    c4.metric("Max risk score", f"{case.max_risk_score:.2f}")
    c5.metric("Status", case.status)
    if show_truth:
        truth = f"FRAUD ({case.fraud_type})" if case.ground_truth_fraud else "LEGITIMATE"
        st.info(f"Ground truth (demo only): **{truth}**")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Payment timeline")
        hist = pd.read_sql(
            "SELECT * FROM scored_transactions WHERE customer_id = ? AND ts BETWEEN "
            "datetime(?, '-7 days') AND datetime(?, '+1 day') ORDER BY ts",
            conn, params=[case.customer_id, case.opened_at, case.last_alert_at], parse_dates=["ts"])
        flagged_ids = {t["txn_id"] for t in evidence["timeline"] if t["flagged"]}
        hist["status"] = hist.txn_id.map(lambda t: "flagged" if t in flagged_ids else "normal")
        fig = px.scatter(hist, x="ts", y="amount", color="status", symbol="channel", log_y=True,
                         color_discrete_map={"flagged": "#d62728", "normal": "#7f7f7f"},
                         hover_data=["merchant", "category", "city", "risk_score"],
                         labels={"ts": "", "amount": "amount (₹, log scale)"})
        fig.update_traces(marker_size=10)
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Flagged payments")
        flagged = pd.DataFrame([
            {"time": t["ts"], "amount (₹)": t["amount"], "merchant": t["merchant"],
             "category": t["category"], "channel": t["channel"], "city": t["city"],
             "device": t["device"], "score": t["risk_score"], "rules": ", ".join(t["rules"]),
             "x usual amount": t["signals"]["amount_vs_recent_avg"],
             "new device": t["signals"]["first_time_device"]}
            for t in evidence["timeline"] if t["flagged"]])
        st.dataframe(flagged, hide_index=True, width="stretch")

        st.subheader("Customer baseline (30 days before case)")
        base = evidence["baseline_behaviour"]
        st.markdown(
            f"- **Home city:** {evidence['customer']['home_city']} · customer since "
            f"{evidence['customer']['customer_since']}\n"
            f"- **Typical payment:** median ₹{base['median_amount_inr']:,.0f}, "
            f"95th percentile ₹{base['p95_amount_inr']:,.0f} ({base['payments_last_30_days']} payments)\n"
            f"- **Usual categories:** {', '.join(base['usual_categories'])}\n"
            f"- **Cities used:** {', '.join(base['cities_used'])} · **Known devices:** "
            f"{', '.join(base['known_devices']) or 'none'}")
        with st.expander("Rules that fired"):
            for rule, desc in evidence["case_overview"]["rules_fired"].items():
                st.markdown(f"- `{rule}` - {desc}")
        with st.expander("Evidence sent to Claude (JSON) - no names or raw device ids"):
            st.json(evidence)

    with right:
        st.subheader("🤖 AI investigation summary")
        existing = latest_summary(conn, case_id)
        label = "Regenerate summary" if existing else "Generate AI summary"
        if st.button(label, type="secondary" if existing else "primary"):
            with st.spinner("Claude is reviewing the evidence ..."):
                result = generate_summary(evidence)
            save_summary(conn, case_id, result)
            st.session_state[f"note_{case_id}"] = result["note"]
            st.rerun()  # redraw so the button label and summary update together
        if existing:
            existing["note"] = st.session_state.get(f"note_{case_id}", "")
            render_summary(existing)
        else:
            st.caption("Claude reads the evidence and drafts a summary. You make the decision.")

        st.divider()
        st.subheader("Analyst decision")
        with st.form(f"decision_{case_id}", clear_on_submit=True):
            decision = st.radio("Decision", list(DECISIONS), format_func=DECISIONS.get)
            note = st.text_area("Notes (required)", placeholder="Why did you decide this?")
            if st.form_submit_button("Record decision", type="primary"):
                if not note.strip():
                    st.error("Please add a note - decisions must be explainable.")
                else:
                    record_decision(conn, case_id, decision, note.strip())
                    st.success("Decision recorded in the audit log.")
                    st.rerun()
        log = pd.read_sql("SELECT decided_at, decision, ai_assessment, analyst_note FROM decisions "
                          "WHERE case_id = ? ORDER BY decided_at DESC", conn, params=[case_id])
        if len(log):
            st.markdown("**Audit log**")
            st.dataframe(log, hide_index=True, width="stretch")


# ---------------------------------------------------------------- model performance
def page_model():
    st.header("Model performance")
    m = json.loads(cfg.METRICS_PATH.read_text())
    st.caption(f"Time-based split: trained on days 0-44 ({m['train_rows']:,} payments), threshold "
               f"chosen on days 45-59, evaluated on days 60-89 ({m['test_rows']:,} payments, "
               f"{m['test_fraud_rows']} fraudulent) that the model never saw.")
    c1, c2, c3 = st.columns(3)
    c1.metric("PR-AUC (test month)", m["pr_auc"], help="Area under the precision-recall curve. "
              "1.0 is perfect; random guessing would score about the fraud rate (~0.2%).")
    c2.metric("Alert threshold", f"{m['threshold']:.3f}")
    c3.metric("Fraud rate", f"{m['test_fraud_rows'] / m['test_rows']:.2%}")

    st.subheader("Rules vs ML model")
    comp = pd.DataFrame(m["comparison"]).T
    st.dataframe(comp, width="stretch")
    st.caption("Precision = share of alerts that are really fraud (analyst time well spent). "
               "Recall = share of fraud that gets caught. Rules alone flood analysts with false alarms.")

    a, b = st.columns(2)
    with a:
        st.subheader("Precision-recall curve")
        pr = pd.DataFrame(m["pr_curve"])
        fig = px.line(pr, x="recall", y="precision", range_x=[0, 1], range_y=[0, 1.02])
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("What the model relies on")
        imp = pd.Series(m["feature_importance"]).sort_values()
        fig = px.bar(imp, orientation="h", labels={"value": "drop in PR-AUC when shuffled", "index": ""})
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig, width="stretch")

    decisions = pd.read_sql("SELECT * FROM decisions", conn)
    if len(decisions):
        st.subheader("AI vs analyst")
        agree = decisions.assign(
            ai_said_fraud=decisions.ai_assessment == "likely_fraud",
            analyst_said_fraud=decisions.decision == "confirmed_fraud")
        st.dataframe(pd.crosstab(agree.ai_said_fraud, agree.analyst_said_fraud), width="stretch")


# ---------------------------------------------------------------- how it works
def page_about():
    st.header("How it works")
    st.markdown("""
```
transactions (SQLite)
   │  SQL window functions: velocity, rolling averages, first-time device / merchant / city
   ▼
features ──► rules (transparent)  ┐
         └─► ML model (gradient boosting, time-based split) ┘──► alerts ──► cases
                                                                            │
                         pseudonymised evidence (JSON) ◄────────────────────┘
                                  │
                                  ▼
                 Claude drafts a structured investigation summary
                                  │
                                  ▼
             human analyst decides ──► audit log (decision + what the AI said)
```

**Responsible AI choices**
- The AI **recommends**, the analyst **decides**. Every decision needs a written reason and is
  logged next to the AI's assessment, so disagreements can be reviewed.
- Claude only receives **pseudonymised, minimal evidence** - no names, masked device ids.
- Output is forced into a **fixed JSON schema** so it can be displayed, stored and audited.
- The prompt tells Claude to weigh **innocent explanations**, because false positives hurt
  real customers.
- If the AI is unavailable the workflow still works with a template summary.
""")
    st.subheader("Rules")
    st.table(pd.DataFrame({"rule": list(RULES), "meaning": [v[0] for v in RULES.values()]}))


{"Alert queue": page_queue, "Investigate case": page_investigate,
 "Model performance": page_model, "How it works": page_about}[st.session_state.page]()

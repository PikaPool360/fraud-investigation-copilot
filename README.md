# 🛡️ Fraud Investigation Copilot

A fraud-detection and investigation tool for retail banking, combining **SQL feature
engineering**, a **machine-learning risk model**, transparent **rules**, and **generative AI
(Claude)** that drafts investigation summaries for a **human analyst who makes the final call**.

> All customers and transactions are **synthetic**. No real banking data is used.

## What it does

1. **Generates realistic banking data**: 800 customers, ~115,000 payments over 90 days, with
   normal habits (home city, favourite merchants, devices), legitimate surprises (trips abroad,
   new phones, bill-splitting bursts, big purchases) and four fraud attack patterns:
   card testing, account takeover, card cloning (impossible travel) and high-value sprees.
2. **Builds behavioural features in SQL** using window functions: payment velocity, rolling
   averages, first-time device / merchant / city, travel speed between payments.
3. **Scores every payment** with a gradient-boosting model, using a time-based split like a
   real deployment (train on the past, test on a future month).
4. **Groups alerts into cases** (same customer, within 24 hours) and ranks them by risk.
5. **Claude drafts an investigation summary** for each case: assessment, key evidence,
   innocent explanations, recommended actions and questions for the customer.
6. **The analyst decides** (confirm fraud / false positive / escalate) with a written reason.
   Every decision is stored in an audit log next to what the AI suggested.

## Results (unseen test month)

| Approach | Precision | Recall |
|---|---|---|
| Rules only | 0.10 | 0.56 |
| ML model only | 0.86 | 0.98 |
| Model + critical rules (used for alerts) | 0.83 | 0.99 |

PR-AUC on the test month: **0.97**. Rules alone would bury analysts in false alarms (9 of 10
alerts wrong). The model cuts that sharply while catching more fraud. The data is synthetic,
so treat these numbers as a demonstration of the method, not a real-world benchmark.

## Architecture

```
transactions (SQLite)
   │  SQL window functions: velocity, rolling averages, first-time device / merchant / city
   ▼
features ──► rules (transparent)                                ┐
         └─► ML model (HistGradientBoosting, time-based split)  ┘──► alerts ──► cases
                                                                                │
                          pseudonymised evidence (JSON) ◄───────────────────────┘
                                   │
                                   ▼
                Claude drafts a structured investigation summary (JSON schema)
                                   │
                                   ▼
            analyst decides ──► audit log (decision + reason + AI's assessment)
```

## Responsible AI design

- **Human in the loop:** the AI recommends, the analyst decides, and every decision needs a reason.
- **Data minimisation:** Claude receives pseudonymous ids and behavioural facts only. It never
  sees names, and device ids are masked.
- **Structured output:** responses follow a fixed JSON schema, so they can be displayed, stored
  and audited.
- **Balanced prompting:** Claude is told to weigh innocent explanations, because false positives
  hurt genuine customers.
- **Graceful degradation:** if the AI is unavailable, a template summary keeps the workflow running.
- **Auditability:** the "AI vs analyst" view shows where humans and the AI disagree.

## Run it locally

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.pipeline            # generate data, train the model, build cases (~10 s)
streamlit run app.py              # open http://localhost:8501
```

### Turning on the AI summaries

The app works without an API key (it shows template summaries). For Claude's analysis,
copy `.env.example` to `.env` and paste a key from
[console.anthropic.com](https://console.anthropic.com):

```
ANTHROPIC_API_KEY=sk-ant-...
```

`.env` is git-ignored, so your key is never committed. Each summary is a single request
to `claude-opus-5-5` and costs a few cents.

## Project structure

```
app.py                  Streamlit dashboard (queue, investigation, model performance)
src/config.py           Settings and reference data
src/generate_data.py    Synthetic customers, payments and fraud attacks
src/features.py         SQL window-function features + pandas
src/detect.py           Rules, ML model, evaluation, case building
src/copilot.py          Evidence builder, Claude summary, audit log
src/pipeline.py         Runs everything end to end
```

## Tech stack

Python · SQL (SQLite window functions) · pandas · scikit-learn · Claude API (Anthropic SDK,
structured outputs) · Streamlit · Plotly

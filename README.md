# Fraud Investigation Copilot

Fraud detection and case investigation for retail banking. An ML model and a set of rules
flag suspicious payments, related alerts are grouped into cases, and an LLM (Claude) drafts an
investigation summary for each case. A human analyst makes the final decision, and every
decision is logged next to the model's and the LLM's output.

Built on synthetic data: 800 customers and ~115k payments over 90 days.

## Why this project

Most fraud alerts are false positives. Analysts spend much of their time pulling together
transaction history to work out whether an alert is real. I wanted to see how far an LLM could
take over that write-up work, while keeping the decision, and the accountability, with a person.

## Pipeline

```
transactions (SQLite)
   │  window functions: velocity, rolling baselines, first-seen device / merchant / city
   ▼
features ──► rules                                              ┐
         └─► HistGradientBoosting (time-based split)            ┘──► alerts ──► cases
                                                                                │
                          pseudonymised case evidence (JSON) ◄──────────────────┘
                                   │
                                   ▼
                     Claude → schema-constrained summary
                                   │
                                   ▼
            analyst decision + reason ──► audit log
```

## Model

**Algorithm:** gradient-boosted decision trees, using scikit-learn's `HistGradientBoostingClassifier`
(the same family as LightGBM: features are binned into histograms, and each new tree corrects the
errors of the trees before it). It is a binary classifier that outputs a fraud probability (0–1)
for every payment.

```python
HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                               max_leaf_nodes=15, l2_regularization=1.0)
```

I picked gradient boosting because the data is tabular, the features have very different
scales and the interactions matter (a large amount is normal on a trip, suspicious on a new
device at 3 am). Trees handle all of that without scaling or manual feature crosses, and
they train in seconds.

**Features (16 per payment)**, all computed from the customer's own history:

| Group | Features |
|---|---|
| Amount | log amount, amount ÷ 30-payment rolling average, 24h spend ÷ usual daily spend |
| Velocity | payments in the last hour, log minutes since the previous payment |
| Location | travel speed implied by the previous payment (haversine distance ÷ time), foreign country, first payment in this city |
| Novelty | first time this device / merchant is used |
| Context | hour, night-time (0–5 am), high-risk category (gift cards, crypto, jewellery, …), channel (card-present / online / UPI) |

**Training and threshold**
- Trained on days 0–44 only.
- The alert threshold is the score that maximises F1 on days 45–59 (0.16 in the current run).
  Fraud is ~0.25% of payments, so the default 0.5 threshold would miss too much.
- Payments over the threshold, plus anything hitting the impossible-travel rule, become alerts.
- Feature importance is measured with permutation importance on the test month. The strongest
  signals are high-risk category, amount, 24h spend ratio and time since the previous payment.

**Rules** (run alongside the model, shown to analysts as reasons):
`VELOCITY`, `NEW_DEVICE_HIGH_VALUE`, `IMPOSSIBLE_TRAVEL`, `NIGHT_HIGH_RISK`, `AMOUNT_SPIKE`.

**Case summaries:** Claude (`claude-opus-5-5`) via the Anthropic API, with structured JSON output.
It does not score payments; it only writes up cases the model has already flagged.

## Results

Evaluated on the final 30 days, which the model never saw during training or threshold tuning:

| Approach | Precision | Recall |
|---|---|---|
| Rules only | 0.10 | 0.56 |
| Gradient boosting (HistGradientBoostingClassifier) | 0.86 | 0.98 |
| Model + impossible-travel rule (production setting) | 0.83 | 0.99 |

PR-AUC 0.97. The data is synthetic, so these numbers show the approach works, not what it
would score on a real bank's data.

## Design decisions

**Synthetic data with deliberate overlap.** My first version reached PR-AUC 1.0, which only
showed that the fraud was too easy to spot. I added legitimate behaviour that resembles fraud:
trips abroad, new phones, UPI bill-splitting bursts, night-time spending and big one-off
purchases. I also made the fraud subtler, for example attacks from the victim's own device,
daytime account takeovers and smaller amounts.

**Features in SQL.** Velocity, rolling averages and first-seen flags are computed with SQLite
window functions (`RANGE BETWEEN 3600 PRECEDING`, `ROW_NUMBER() OVER (PARTITION BY customer, device)`),
much as they would be computed in a warehouse.

**Time-based split, not random.** Days 0–44 for training, days 45–59 to choose the alert
threshold, days 60–89 for testing. A random split would leak future behaviour into training.

**No class re-weighting.** `class_weight="balanced"` squeezed every alert's score into
0.98–0.99, which made the scores useless for prioritising cases. Without it, scores spread out
and the threshold handles the class imbalance. In the current run, every case ranked critical
or high is real fraud.

**Velocity is a signal, not an alert.** On its own the velocity rule fired on hundreds of
legitimate UPI bursts, so it now feeds the model rather than raising alerts directly.

**LLM guardrails.**
- Claude receives pseudonymised evidence only: no names, and masked device ids.
- Output is constrained to a JSON schema covering assessment, evidence, innocent explanations,
  recommended actions and questions for the customer.
- The prompt asks Claude to weigh innocent explanations, because blocking a genuine customer
  has a real cost.
- The LLM recommends; an analyst must record a decision and a reason. The audit log keeps both
  the LLM's assessment and the human decision, so disagreements can be reviewed.
- If the API is unavailable, a rule-based template summary is used, so the workflow keeps running.

## Running it

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline     # generate data, train, build cases
streamlit run app.py
```

LLM summaries need `ANTHROPIC_API_KEY` set in `.env` (see `.env.example`). Without it, the app
falls back to template summaries.

## Layout

| Path | Purpose |
|---|---|
| `src/generate_data.py` | synthetic customers, behaviour and fraud scenarios |
| `src/features.py` | SQL window-function features |
| `src/detect.py` | rules, model training, evaluation, case grouping |
| `src/copilot.py` | evidence builder, LLM call, audit log |
| `app.py` | Streamlit dashboard: alert queue, case investigation, model metrics |

## Next steps

- Run the pipeline on a public dataset (PaySim) alongside the synthetic data
- Evaluate the LLM summaries against analyst decisions
- SHAP-based per-alert explanations

**Stack:** Python, SQL (SQLite), pandas, scikit-learn, Anthropic API, Streamlit, Plotly

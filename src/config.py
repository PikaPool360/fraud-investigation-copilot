"""Central configuration: paths, simulation settings and reference data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "bank.db"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Claude model used for investigation summaries.
CLAUDE_MODEL = "claude-opus-5-5"

# --- Simulation settings -------------------------------------------------
SEED = 42
START_DATE = "2026-08-01"
N_DAYS = 90
N_CUSTOMERS = 800
FRAUD_CUSTOMER_RATE = 0.10   # share of customers who suffer one fraud attack

# Time-based split: train on the first 60 days, test on the last 30.
# Days 45-60 are held out inside training to pick the alert threshold.
VALIDATION_START_DAY = 45
TEST_START_DAY = 60

# City -> (latitude, longitude, country code)
CITIES = {
    "Mumbai": (19.076, 72.878, "IN"),
    "Delhi": (28.704, 77.102, "IN"),
    "Bengaluru": (12.972, 77.595, "IN"),
    "Hyderabad": (17.385, 78.487, "IN"),
    "Chennai": (13.083, 80.271, "IN"),
    "Kolkata": (22.573, 88.364, "IN"),
    "Pune": (18.520, 73.857, "IN"),
    "Ahmedabad": (23.023, 72.571, "IN"),
    "Kochi": (9.931, 76.267, "IN"),
    "Jaipur": (26.912, 75.787, "IN"),
    "London": (51.507, -0.128, "GB"),
    "Dubai": (25.205, 55.271, "AE"),
    "Singapore": (1.352, 103.820, "SG"),
    "New York": (40.713, -74.006, "US"),
    "Bangkok": (13.756, 100.502, "TH"),
}

HIGH_RISK_CATEGORIES = {
    "electronics", "jewellery", "gift_cards", "crypto_exchange", "intl_money_transfer",
}

# Device id used for physical card payments (no phone/browser involved).
CARD_PRESENT_DEVICE = "CARD-PRESENT"

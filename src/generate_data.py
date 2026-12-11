"""Generate a synthetic retail-banking dataset with labelled fraud attacks.

All data is fake. Each customer gets a consistent spending profile (home city,
usual categories, favourite merchants, devices), occasional legitimate trips
and big purchases (these create realistic false positives), and about 10% of
customers suffer one of four fraud attacks:

* card_testing        - burst of tiny online payments, then large purchases
* account_takeover    - new device, night-time, large transfers / crypto
* impossible_travel   - cloned card used abroad minutes after a home purchase
* high_value_spree    - stolen card used for jewellery / electronics in another city
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
from faker import Faker

from . import config as cfg

# Category -> typical amount multiplier relative to the customer's spend scale
NORMAL_CATEGORIES = {
    "groceries": 0.6, "restaurants": 0.8, "fuel": 1.2, "utilities": 2.0,
    "shopping": 1.5, "travel": 4.0, "entertainment": 0.9, "healthcare": 1.8,
    "p2p_transfer": 2.5,
}
HIGH_RISK_MULTIPLIERS = {
    "electronics": 5.0, "jewellery": 8.0, "gift_cards": 2.0,
    "crypto_exchange": 6.0, "intl_money_transfer": 6.0,
}
MERCHANT_SUFFIX = {
    "groceries": "Grocers", "restaurants": "Kitchen", "fuel": "Fuels",
    "utilities": "Power & Utilities", "shopping": "Retail", "travel": "Travels",
    "entertainment": "Cinemas", "healthcare": "Pharmacy", "p2p_transfer": "UPI Transfer",
    "electronics": "Electronics", "jewellery": "Jewellers", "gift_cards": "Gift Cards Online",
    "crypto_exchange": "Crypto Exchange", "intl_money_transfer": "Global Remit",
}
DOMESTIC = [c for c, v in cfg.CITIES.items() if v[2] == "IN"]
FOREIGN = [c for c, v in cfg.CITIES.items() if v[2] != "IN"]
CHANNELS = ["card_present", "online", "upi"]
HOUR_WEIGHTS = np.array(
    [1, .5, .3, .2, .2, .4, 1, 2, 4, 5, 6, 6, 7, 6, 5, 5, 6, 7, 8, 8, 7, 5, 3, 2], float
)
HOUR_WEIGHTS /= HOUR_WEIGHTS.sum()


def _distance(city_a: str, city_b: str) -> float:
    """Great-circle distance between two cities in km."""
    lat1, lon1 = np.radians(cfg.CITIES[city_a][:2])
    lat2, lon2 = np.radians(cfg.CITIES[city_b][:2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(a)))


def _device_id(rng: np.random.Generator) -> str:
    return f"D{rng.integers(10**7, 10**8)}"


def _make_merchants(fake: Faker) -> dict[str, list[str]]:
    merchants = {}
    for cat, suffix in MERCHANT_SUFFIX.items():
        names = set()
        while len(names) < 12:
            names.add(f"{fake.last_name()} {suffix}")
        merchants[cat] = sorted(names)
    return merchants


def _make_customers(fake: Faker, rng: np.random.Generator, merchants) -> list[dict]:
    start = pd.Timestamp(cfg.START_DATE)
    city_weights = np.array([18, 16, 16, 14, 10, 8, 7, 5, 3, 3], float)
    city_weights /= city_weights.sum()
    cats = list(NORMAL_CATEGORIES)
    customers = []
    for i in range(cfg.N_CUSTOMERS):
        n_devices = rng.choice([1, 2], p=[0.7, 0.3])
        customers.append({
            "customer_id": f"C{i:05d}",
            "name": fake.name(),
            "age": int(rng.integers(21, 70)),
            "home_city": str(rng.choice(DOMESTIC, p=city_weights)),
            "home_country": "IN",
            "account_open_date": (start - pd.Timedelta(days=int(rng.integers(60, 3650)))).date().isoformat(),
            # private profile used only for simulation
            "_scale": float(rng.lognormal(np.log(600), 0.5)),
            "_rate": float(rng.uniform(0.6, 2.5)),
            "_cat_pref": rng.dirichlet(np.ones(len(cats)) * 0.8),
            "_channel_pref": rng.dirichlet([3, 2, 3]),
            "_devices": [_device_id(rng) for _ in range(n_devices)],
            # ~25% of customers switch to a new phone at some point (legit "new device")
            "_new_phone_day": int(rng.integers(5, cfg.N_DAYS)) if rng.random() < 0.25 else None,
            # some customers are night owls
            "_night_owl": bool(rng.random() < 0.08),
            "_favourites": {c: list(rng.choice(merchants[c], 3, replace=False)) for c in merchants},
        })
    return customers


def _txn(cust, ts, amount, category, merchant, channel, city, device, is_fraud=0, fraud_type=None):
    return {
        "customer_id": cust["customer_id"],
        "ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "amount": round(max(float(amount), 1.0), 2),
        "merchant": merchant,
        "category": category,
        "channel": channel,
        "city": city,
        "country": cfg.CITIES[city][2],
        "device_id": device,
        "is_fraud": is_fraud,
        "fraud_type": fraud_type,
    }


def _normal_transactions(cust, rng, merchants) -> list[dict]:
    start = pd.Timestamp(cfg.START_DATE)
    cats = list(NORMAL_CATEGORIES)
    rows = []

    # Optional legitimate trip (domestic or abroad) - a source of false positives.
    trip = None
    if rng.random() < 0.18:
        t_start = int(rng.integers(0, cfg.N_DAYS - 5))
        abroad = rng.random() < 0.3
        options = FOREIGN if abroad else [c for c in DOMESTIC if c != cust["home_city"]]
        trip = (t_start, t_start + int(rng.integers(2, 6)), str(rng.choice(options)))

    hour_weights = HOUR_WEIGHTS
    if cust["_night_owl"]:
        hour_weights = HOUR_WEIGHTS.copy()
        hour_weights[0:4] *= 8
        hour_weights /= hour_weights.sum()
    new_phone = _device_id(rng) if cust["_new_phone_day"] is not None else None

    for day in range(cfg.N_DAYS):
        on_trip = trip is not None and trip[0] <= day < trip[1]
        city = trip[2] if on_trip else cust["home_city"]
        devices = cust["_devices"]
        if new_phone and day >= cust["_new_phone_day"]:
            devices = [new_phone] + devices[1:]

        # Legit burst of small UPI payments (splitting a bill, a fair, a market) -
        # looks a lot like card testing.
        if rng.random() < 0.012:
            t = start + pd.Timedelta(days=day, hours=int(rng.integers(10, 22)), minutes=int(rng.integers(60)))
            for _ in range(int(rng.integers(3, 8))):
                cat = str(rng.choice(["p2p_transfer", "restaurants", "shopping"]))
                rows.append(_txn(cust, t, rng.uniform(20, 400), cat, str(rng.choice(merchants[cat])),
                                 "upi", city, devices[0]))
                t += pd.Timedelta(minutes=float(rng.uniform(1, 9)))

        for _ in range(rng.poisson(cust["_rate"] * (1.3 if on_trip else 1.0))):
            ts = start + pd.Timedelta(days=day, hours=int(rng.choice(24, p=hour_weights)),
                                      minutes=int(rng.integers(60)), seconds=int(rng.integers(60)))
            # Occasionally a legitimate big-ticket purchase in a high-risk category
            # (more likely right after getting a new phone or while travelling).
            big_buy_p = 0.02
            if new_phone and 0 <= day - cust["_new_phone_day"] < 3:
                big_buy_p = 0.15
            if on_trip:
                big_buy_p = 0.06
            if rng.random() < big_buy_p:
                category = str(rng.choice(["electronics", "jewellery", "gift_cards", "intl_money_transfer"],
                                          p=[0.45, 0.3, 0.15, 0.1]))
                mult = HIGH_RISK_MULTIPLIERS[category] * float(rng.uniform(0.5, 2.0))
            else:
                category = str(rng.choice(cats, p=cust["_cat_pref"]))
                if on_trip and rng.random() < 0.3:
                    category = str(rng.choice(["travel", "restaurants"]))
                mult = NORMAL_CATEGORIES[category]
            amount = cust["_scale"] * mult * rng.lognormal(0, 0.55)
            channel = "card_present" if on_trip and cfg.CITIES[city][2] != "IN" else \
                str(rng.choice(CHANNELS, p=cust["_channel_pref"]))
            if rng.random() < 0.8:
                merchant = str(rng.choice(cust["_favourites"][category]))
            else:
                merchant = str(rng.choice(merchants[category]))
            if channel == "card_present":
                device = cfg.CARD_PRESENT_DEVICE
            elif rng.random() < 0.01:
                device = _device_id(rng)  # logged in from a friend's phone / office laptop
            else:
                device = str(rng.choice(devices, p=[0.85, 0.15] if len(devices) == 2 else [1.0]))
            rows.append(_txn(cust, ts, amount, category, merchant, channel, city, device))
    return rows


def _fraud_transactions(cust, rng, merchants) -> list[dict]:
    start = pd.Timestamp(cfg.START_DATE)
    scenario = str(rng.choice(["card_testing", "account_takeover", "impossible_travel", "high_value_spree"]))
    day = int(rng.integers(3, cfg.N_DAYS - 1))
    home = cust["home_city"]
    rows = []

    # Fraudsters don't always look obvious: some use the victim's own (compromised)
    # device, some act in daytime, some keep amounts moderate.
    def fraud_device():
        return _device_id(rng) if rng.random() < 0.7 else cust["_devices"][0]

    if scenario == "card_testing":
        device = fraud_device()
        t = start + pd.Timedelta(days=day, hours=int(rng.integers(0, 24)), minutes=int(rng.integers(60)))
        for _ in range(int(rng.integers(2, 9))):
            rows.append(_txn(cust, t, rng.uniform(10, 99), "gift_cards",
                             str(rng.choice(merchants["gift_cards"])), "online", home, device, 1, scenario))
            t += pd.Timedelta(minutes=float(rng.uniform(1, 6)))
        for _ in range(int(rng.integers(1, 3))):
            t += pd.Timedelta(minutes=float(rng.uniform(3, 30)))
            cat = str(rng.choice(["electronics", "gift_cards"]))
            amount = max(cust["_scale"] * rng.uniform(4, 15), rng.uniform(5_000, 40_000))
            rows.append(_txn(cust, t, amount, cat, str(rng.choice(merchants[cat])),
                             "online", home, device, 1, scenario))

    elif scenario == "account_takeover":
        device = fraud_device()
        hour = int(rng.integers(0, 5)) if rng.random() < 0.6 else int(rng.integers(9, 22))
        t = start + pd.Timedelta(days=day, hours=hour, minutes=int(rng.integers(60)))
        for _ in range(int(rng.integers(1, 4))):
            cat = str(rng.choice(["intl_money_transfer", "crypto_exchange", "p2p_transfer"]))
            amount = max(cust["_scale"] * rng.uniform(5, 30), rng.uniform(5_000, 25_000))
            channel = "upi" if cat == "p2p_transfer" else "online"
            rows.append(_txn(cust, t, amount, cat, str(rng.choice(merchants[cat])),
                             channel, home, device, 1, scenario))
            t += pd.Timedelta(minutes=float(rng.uniform(5, 60)))

    elif scenario == "impossible_travel":
        t = start + pd.Timedelta(days=day, hours=int(rng.integers(9, 20)), minutes=int(rng.integers(60)))
        # The genuine customer buys groceries at home ...
        rows.append(_txn(cust, t, cust["_scale"] * 0.6 * rng.lognormal(0, 0.4), "groceries",
                         str(rng.choice(cust["_favourites"]["groceries"])), "card_present", home,
                         cfg.CARD_PRESENT_DEVICE))
        # ... while a cloned card is used far away shortly after (abroad or a distant Indian city).
        far_domestic = [c for c in DOMESTIC
                        if c != home and _distance(home, c) > 900]
        city = str(rng.choice(FOREIGN)) if rng.random() < 0.6 or not far_domestic else str(rng.choice(far_domestic))
        t += pd.Timedelta(minutes=float(rng.uniform(20, 90)))
        for _ in range(int(rng.integers(1, 4))):
            cat = str(rng.choice(["electronics", "jewellery", "shopping"]))
            amount = max(cust["_scale"] * rng.uniform(4, 20), rng.uniform(5_000, 25_000))
            rows.append(_txn(cust, t, amount, cat, str(rng.choice(merchants[cat])),
                             "card_present", city, cfg.CARD_PRESENT_DEVICE, 1, scenario))
            t += pd.Timedelta(minutes=float(rng.uniform(10, 40)))

    else:  # high_value_spree
        city = str(rng.choice([c for c in DOMESTIC if c != home])) if rng.random() < 0.7 else home
        t = start + pd.Timedelta(days=day, hours=int(rng.integers(11, 20)), minutes=int(rng.integers(60)))
        for _ in range(int(rng.integers(2, 6))):
            cat = str(rng.choice(["electronics", "jewellery", "shopping"]))
            amount = max(cust["_scale"] * rng.uniform(4, 12), rng.uniform(4_000, 12_000))
            rows.append(_txn(cust, t, amount, cat, str(rng.choice(merchants[cat])),
                             "card_present", city, cfg.CARD_PRESENT_DEVICE, 1, scenario))
            t += pd.Timedelta(minutes=float(rng.uniform(10, 30)))
    return rows


def generate(db_path=cfg.DB_PATH) -> dict:
    """Create the SQLite database with customers, cities and transactions."""
    rng = np.random.default_rng(cfg.SEED)
    fake = Faker("en_IN")
    Faker.seed(cfg.SEED)

    merchants = _make_merchants(fake)
    customers = _make_customers(fake, rng, merchants)
    victims = set(rng.choice(len(customers), int(len(customers) * cfg.FRAUD_CUSTOMER_RATE), replace=False))

    rows = []
    for i, cust in enumerate(customers):
        rows += _normal_transactions(cust, rng, merchants)
        if i in victims:
            rows += _fraud_transactions(cust, rng, merchants)

    txns = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    txns.insert(0, "txn_id", [f"T{i:07d}" for i in range(len(txns))])
    cust_df = pd.DataFrame([{k: v for k, v in c.items() if not k.startswith("_")} for c in customers])
    cities = pd.DataFrame([{"city": c, "lat": v[0], "lon": v[1], "country": v[2]} for c, v in cfg.CITIES.items()])

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        # Drop old tables rather than deleting the file, so this works while the app is open.
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            conn.execute(f'DROP TABLE "{table}"')
        cust_df.to_sql("customers", conn, index=False)
        cities.to_sql("cities", conn, index=False)
        txns.to_sql("transactions", conn, index=False)
        conn.execute("CREATE INDEX idx_txn_customer_ts ON transactions(customer_id, ts)")

    return {
        "customers": len(cust_df),
        "transactions": len(txns),
        "fraud_transactions": int(txns.is_fraud.sum()),
        "fraud_by_type": txns[txns.is_fraud == 1].fraud_type.value_counts().to_dict(),
    }


if __name__ == "__main__":
    print(generate())

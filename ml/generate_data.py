"""Synthetic credit card transaction generator.

Generates a customer population first (home location, spending profile,
preferred merchants), then simulates each customer's transaction sequence
over a time window, and finally injects fraud episodes drawn from four
distinct archetypes:

  1. card_testing   - burst of small online transactions within minutes
  2. large_amount   - purchase far above *that customer's* typical spend,
                      weighted toward early-morning hours
  3. geo_anomaly    - card-not-present transaction far from home
  4. slow_burn      - account takeover: a handful of medium transactions at
                      unfamiliar merchants (intentionally the weakest signal)

Fraud feature distributions deliberately overlap the tails of legitimate
behavior (legitimate 2am travel purchases exist too), so the fraud signal is
learnable but not trivially separable.

Usage:
    python ml/generate_data.py --seed 42 --out data/raw/transactions.csv
"""

import argparse
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.features import CHANNELS, MERCHANT_CATEGORIES  # noqa: E402

START_DATE = pd.Timestamp("2026-01-01")
WINDOW_DAYS = 180

# Relative size of merchant pools per category (scaled to ~5000 merchants)
MERCHANT_POOL_SIZES = {
    "grocery": 300, "gas": 200, "restaurant": 800, "online_retail": 1000,
    "electronics": 300, "travel": 400, "entertainment": 400,
    "utilities": 100, "atm_withdrawal": 500, "other": 600,
}

# Multiplier applied to a customer's baseline spend, by category
CATEGORY_AMOUNT_MULT = {
    "grocery": 1.0, "gas": 0.7, "restaurant": 0.8, "online_retail": 1.2,
    "electronics": 3.0, "travel": 4.0, "entertainment": 1.0,
    "utilities": 1.5, "atm_withdrawal": 1.2, "other": 1.0,
}

# Hour-of-day sampling weights for legitimate transactions: daytime-heavy
# with a small but real overnight tail (night-shift workers, travelers).
LEGIT_HOUR_WEIGHTS = np.array(
    [1.0, 0.6, 0.4, 0.3, 0.4, 0.8, 2.0, 4.0, 6.0, 7.0, 8.0, 9.0,
     10.0, 9.5, 8.5, 8.0, 8.5, 9.5, 10.5, 10.0, 8.0, 6.0, 4.0, 2.0]
)
LEGIT_HOUR_P = LEGIT_HOUR_WEIGHTS / LEGIT_HOUR_WEIGHTS.sum()

# Early-morning-heavy hours for the large_amount archetype
ODD_HOUR_WEIGHTS = np.array(
    [6.0, 7.0, 8.0, 8.0, 7.0, 5.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0,
     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 3.0, 4.0]
)
ODD_HOUR_P = ODD_HOUR_WEIGHTS / ODD_HOUR_WEIGHTS.sum()

FRAUD_ARCHETYPE_MIX = {
    "card_testing": 0.30,
    "large_amount": 0.25,
    "geo_anomaly": 0.25,
    "slow_burn": 0.20,
}


def build_merchant_pools(rng):
    return {
        cat: [f"m_{cat}_{i:04d}" for i in range(size)]
        for cat, size in MERCHANT_POOL_SIZES.items()
    }


def build_customers(n_customers, merchant_pools, rng):
    customers = []
    for i in range(n_customers):
        n_pref = rng.integers(3, 5)
        preferred = list(rng.choice(MERCHANT_CATEGORIES, size=n_pref, replace=False))
        # Habitual merchants: real customers repeat the same grocery store /
        # gas station constantly, so most legit transactions reuse these.
        favorites = [
            (cat, str(m))
            for cat in preferred
            for m in rng.choice(merchant_pools[cat], size=int(rng.integers(1, 4)), replace=False)
        ]
        customers.append({
            "customer_id": f"c_{i:05d}",
            # Baseline mean transaction amount; median ~$55, long right tail
            "spend_mean": float(rng.lognormal(4.0, 0.5)),
            "preferred_categories": preferred,
            "favorite_merchants": favorites,
            # Average transactions per day (varies by customer)
            "txn_rate": float(rng.gamma(2.0, 0.14)),
            # Whether this customer skews toward late-night activity
            "night_owl": bool(rng.random() < 0.06),
        })
    return customers


def pick_merchant(cust, category, merchant_pools, rng, favorite_p=0.85):
    """Reuse one of the customer's habitual merchants most of the time;
    occasionally try somewhere genuinely new."""
    favs = [m for c, m in cust["favorite_merchants"] if c == category]
    if favs and rng.random() < favorite_p:
        return str(rng.choice(favs))
    return str(rng.choice(merchant_pools[category]))


def random_timestamp(rng, hour_p):
    day = int(rng.integers(0, WINDOW_DAYS))
    hour = int(rng.choice(24, p=hour_p))
    return (START_DATE + pd.Timedelta(days=day, hours=hour,
                                      minutes=int(rng.integers(0, 60)),
                                      seconds=int(rng.integers(0, 60))))


def sample_amount(rng, base_mean, category, sigma=0.7):
    mean = base_mean * CATEGORY_AMOUNT_MULT[category]
    return max(1.0, round(float(rng.lognormal(np.log(mean), sigma)), 2))


def legit_channel_and_card(rng, category):
    if category == "online_retail":
        return "online", False
    if category == "atm_withdrawal":
        return "atm", True
    if rng.random() < 0.22:  # some of every category happens online
        return "online", False
    return "in_store", rng.random() > 0.04

def legit_distance(rng, category):
    # Mostly near home; occasional legitimate travel, more so for the
    # travel category — this is deliberate overlap with the geo archetype.
    far_p = 0.30 if category == "travel" else 0.03
    if rng.random() < far_p:
        return round(float(rng.uniform(200, 3000)), 1)
    return round(float(rng.exponential(6.0)), 1)


def generate_legit_transactions(customers, merchant_pools, n_target, rng):
    rows = []
    rates = np.array([c["txn_rate"] for c in customers])
    # Scale customer rates so expected total matches the target row count
    scale = n_target / (rates.sum() * WINDOW_DAYS)
    for cust in customers:
        n_txns = rng.poisson(cust["txn_rate"] * scale * WINDOW_DAYS)
        hour_p = LEGIT_HOUR_P
        if cust["night_owl"]:
            shifted = np.roll(LEGIT_HOUR_WEIGHTS, 12)
            hour_p = shifted / shifted.sum()
        for _ in range(n_txns):
            if rng.random() < 0.80:
                category = str(rng.choice(cust["preferred_categories"]))
            else:
                category = str(rng.choice(MERCHANT_CATEGORIES))
            channel, card_present = legit_channel_and_card(rng, category)
            rows.append({
                "customer_id": cust["customer_id"],
                "timestamp": random_timestamp(rng, hour_p),
                "amount": sample_amount(rng, cust["spend_mean"], category),
                "merchant_category": category,
                "merchant_id": pick_merchant(cust, category, merchant_pools, rng),
                "card_present": card_present,
                "channel": channel,
                "distance_from_home_km": legit_distance(rng, category),
                "is_fraud": 0,
            })
    return rows


def fraud_card_testing(cust, merchant_pools, rng):
    """Burst of 3-8 small online transactions within minutes."""
    start = random_timestamp(rng, np.full(24, 1 / 24))
    rows = []
    for i in range(int(rng.integers(3, 9))):
        category = str(rng.choice(["online_retail", "other", "entertainment"]))
        rows.append({
            "customer_id": cust["customer_id"],
            "timestamp": start + pd.Timedelta(seconds=int(rng.integers(30, 300)) * i),
            "amount": max(1.0, round(float(rng.uniform(0.5, 22.0)), 2)),
            "merchant_category": category,
            "merchant_id": str(rng.choice(merchant_pools[category])),
            "card_present": False,
            "channel": "online",
            "distance_from_home_km": round(float(rng.exponential(60.0)), 1),
            "is_fraud": 1,
        })
    return rows


def fraud_large_amount(cust, merchant_pools, rng):
    """1-2 purchases at 6-20x the customer's own baseline, odd hours."""
    rows = []
    for _ in range(int(rng.integers(1, 3))):
        category = str(rng.choice(["electronics", "online_retail", "travel", "other"]))
        mult = float(rng.uniform(6.0, 20.0))
        channel, card_present = ("online", False) if rng.random() < 0.6 else ("in_store", True)
        rows.append({
            "customer_id": cust["customer_id"],
            "timestamp": random_timestamp(rng, ODD_HOUR_P),
            "amount": round(cust["spend_mean"] * mult * float(rng.lognormal(0, 0.25)), 2),
            "merchant_category": category,
            # Occasionally hits a merchant the victim already uses (stolen
            # card at a big retailer) so merchant novelty isn't a fraud proxy
            "merchant_id": pick_merchant(cust, category, merchant_pools, rng, favorite_p=0.15),
            "card_present": card_present,
            "channel": channel,
            "distance_from_home_km": round(float(rng.exponential(25.0)), 1),
            "is_fraud": 1,
        })
    return rows


def fraud_geo_anomaly(cust, merchant_pools, rng):
    """Card-not-present transactions far from home, unfamiliar categories."""
    unfamiliar = [c for c in MERCHANT_CATEGORIES if c not in cust["preferred_categories"]]
    rows = []
    for _ in range(int(rng.integers(1, 4))):
        category = str(rng.choice(unfamiliar))
        rows.append({
            "customer_id": cust["customer_id"],
            "timestamp": random_timestamp(rng, np.full(24, 1 / 24)),
            "amount": sample_amount(rng, cust["spend_mean"] * 1.5, category, sigma=0.8),
            "merchant_category": category,
            "merchant_id": str(rng.choice(merchant_pools[category])),
            "card_present": rng.random() < 0.08,
            "channel": str(rng.choice(["online", "in_store"], p=[0.85, 0.15])),
            "distance_from_home_km": round(float(rng.uniform(800, 9000)), 1),
            "is_fraud": 1,
        })
    return rows


def fraud_slow_burn(cust, merchant_pools, rng):
    """Account takeover: medium transactions at unfamiliar merchants over ~a
    day, normal hours — intentionally the hardest archetype to detect."""
    unfamiliar = [c for c in MERCHANT_CATEGORIES if c not in cust["preferred_categories"]]
    start = random_timestamp(rng, LEGIT_HOUR_P)
    rows = []
    for _ in range(int(rng.integers(3, 6))):
        # Mostly unfamiliar merchants, but ~12% blend into the victim's
        # normal habits — this is what keeps the archetype hard to detect
        if rng.random() < 0.12:
            category = str(rng.choice(cust["preferred_categories"]))
            merchant = pick_merchant(cust, category, merchant_pools, rng)
        else:
            category = str(rng.choice(unfamiliar))
            merchant = str(rng.choice(merchant_pools[category]))
        channel, card_present = ("online", False) if rng.random() < 0.6 else ("in_store", True)
        rows.append({
            "customer_id": cust["customer_id"],
            "timestamp": start + pd.Timedelta(minutes=int(rng.integers(30, 1440))),
            "amount": sample_amount(rng, cust["spend_mean"] * float(rng.uniform(1.8, 4.0)), category),
            "merchant_category": category,
            "merchant_id": merchant,
            "card_present": card_present,
            "channel": channel,
            "distance_from_home_km": round(float(rng.exponential(30.0)), 1),
            "is_fraud": 1,
        })
    return rows


FRAUD_GENERATORS = {
    "card_testing": fraud_card_testing,
    "large_amount": fraud_large_amount,
    "geo_anomaly": fraud_geo_anomaly,
    "slow_burn": fraud_slow_burn,
}


def generate_fraud_transactions(customers, merchant_pools, n_target, rng):
    rows = []
    counts = {name: 0 for name in FRAUD_GENERATORS}
    targets = {name: n_target * frac for name, frac in FRAUD_ARCHETYPE_MIX.items()}
    while len(rows) < n_target:
        # Pick the archetype furthest below its target share
        name = min(counts, key=lambda k: counts[k] / targets[k])
        victim = customers[int(rng.integers(0, len(customers)))]
        episode = FRAUD_GENERATORS[name](victim, merchant_pools, rng)
        rows.extend(episode)
        counts[name] += len(episode)
    return rows[:n_target]


def add_derived_features(df):
    """Compute per-customer sequence features: time since last transaction,
    trailing 1h/24h velocity, and first-time-merchant flag."""
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)
    df["is_new_merchant"] = ~df.duplicated(subset=["customer_id", "merchant_id"])

    grp = df.groupby("customer_id", sort=False)
    df["time_since_last_transaction_sec"] = (
        grp["timestamp"].diff().dt.total_seconds().fillna(-1.0)
    )

    # Trailing-window velocity via a time-indexed rolling count per customer.
    # rolling includes the current row, so subtract 1 to count predecessors.
    def velocity(window):
        counts = grp.apply(
            lambda g: g.set_index("timestamp")["amount"].rolling(window).count(),
            include_groups=False,
        )
        return counts.to_numpy().astype(int) - 1

    df["transaction_velocity_1h"] = velocity("1h")
    df["transaction_velocity_24h"] = velocity("24h")

    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["transaction_id"] = [uuid.uuid4().hex for _ in range(len(df))]
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-customers", type=int, default=3000)
    parser.add_argument("--n-transactions", type=int, default=150_000)
    parser.add_argument("--fraud-rate", type=float, default=0.004)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/raw/transactions.csv"))
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n_fraud = int(args.n_transactions * args.fraud_rate)
    n_legit = args.n_transactions - n_fraud

    print(f"Generating {args.n_customers} customers...")
    merchant_pools = build_merchant_pools(rng)
    customers = build_customers(args.n_customers, merchant_pools, rng)

    print(f"Generating ~{n_legit} legitimate transactions...")
    rows = generate_legit_transactions(customers, merchant_pools, n_legit, rng)

    print(f"Injecting {n_fraud} fraudulent transactions...")
    rows += generate_fraud_transactions(customers, merchant_pools, n_fraud, rng)

    df = add_derived_features(pd.DataFrame(rows))

    col_order = [
        "transaction_id", "customer_id", "timestamp", "amount",
        "merchant_category", "merchant_id", "is_new_merchant", "card_present",
        "channel", "distance_from_home_km", "hour_of_day", "day_of_week",
        "time_since_last_transaction_sec", "transaction_velocity_1h",
        "transaction_velocity_24h", "is_fraud",
    ]
    df = df[col_order]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    fraud_count = int(df["is_fraud"].sum())
    print("\n--- Summary ---")
    print(f"Rows:        {len(df):,}")
    print(f"Customers:   {df['customer_id'].nunique():,}")
    print(f"Fraud rows:  {fraud_count:,} ({fraud_count / len(df):.3%})")
    print(f"Date range:  {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"NaNs:        {int(df.isna().sum().sum())}")
    print(f"Saved to:    {args.out}")


if __name__ == "__main__":
    main()

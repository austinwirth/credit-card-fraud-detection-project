import { useState } from "react";
import { predict } from "../api/client";
import TransactionForm from "../components/TransactionForm";
import PredictionResult from "../components/PredictionResult";
import { CHANNELS, MERCHANT_CATEGORIES } from "../types";
import type { PredictionResponse, TransactionInput } from "../types";

const DEFAULT_TXN: TransactionInput = {
  amount: 42.5,
  merchant_category: "grocery",
  channel: "in_store",
  card_present: true,
  is_new_merchant: false,
  distance_from_home_km: 4.2,
  hour_of_day: 14,
  day_of_week: 2,
  time_since_last_transaction_sec: 36000,
  transaction_velocity_1h: 0,
  transaction_velocity_24h: 2,
};

function pick<T>(arr: readonly T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

/** Plausible values — roughly half the time it leans suspicious so both
 * outcomes are easy to demo. */
function randomTransaction(): TransactionInput {
  const suspicious = Math.random() < 0.5;
  const channel = suspicious ? "online" : pick(CHANNELS);
  return {
    amount: suspicious
      ? Math.round(Math.random() * 2500 * 100) / 100 + 200
      : Math.round(Math.random() * 150 * 100) / 100 + 5,
    merchant_category: pick(MERCHANT_CATEGORIES),
    channel,
    card_present: channel === "online" ? false : Math.random() > 0.1,
    is_new_merchant: suspicious ? Math.random() < 0.9 : Math.random() < 0.2,
    distance_from_home_km: suspicious
      ? Math.round(Math.random() * 8000 * 10) / 10
      : Math.round(Math.random() * 30 * 10) / 10,
    hour_of_day: suspicious ? pick([0, 1, 2, 3, 4, 23]) : 8 + Math.floor(Math.random() * 13),
    day_of_week: Math.floor(Math.random() * 7),
    time_since_last_transaction_sec: suspicious
      ? Math.floor(Math.random() * 600)
      : Math.floor(Math.random() * 172800),
    transaction_velocity_1h: suspicious ? 2 + Math.floor(Math.random() * 6) : Math.floor(Math.random() * 2),
    transaction_velocity_24h: suspicious ? 5 + Math.floor(Math.random() * 10) : Math.floor(Math.random() * 4),
  };
}

export default function PredictPage() {
  const [txn, setTxn] = useState<TransactionInput>(DEFAULT_TXN);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const submit = async () => {
    setLoading(true);
    setError(null);
    try {
      setResult(await predict(txn));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <TransactionForm
        value={txn}
        onChange={setTxn}
        onSubmit={submit}
        onRandomize={() => {
          setTxn(randomTransaction());
          setResult(null);
        }}
        loading={loading}
      />
      {error && <p className="error">{error}</p>}
      {result && <PredictionResult result={result} />}
    </>
  );
}

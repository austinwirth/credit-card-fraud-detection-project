import { CHANNELS, MERCHANT_CATEGORIES } from "../types";
import type { TransactionInput } from "../types";

interface Props {
  value: TransactionInput;
  onChange: (value: TransactionInput) => void;
  onSubmit: () => void;
  onRandomize: () => void;
  loading: boolean;
}

const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

export default function TransactionForm({ value, onChange, onSubmit, onRandomize, loading }: Props) {
  const set = <K extends keyof TransactionInput>(key: K, v: TransactionInput[K]) =>
    onChange({ ...value, [key]: v });

  return (
    <form
      className="card"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <h2>Transaction details</h2>
      <div className="form-grid">
        <div className="field">
          <label>Amount (USD)</label>
          <input
            type="number" min="0.01" step="0.01" required
            value={value.amount}
            onChange={(e) => set("amount", Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Merchant category</label>
          <select
            value={value.merchant_category}
            onChange={(e) => set("merchant_category", e.target.value as TransactionInput["merchant_category"])}
          >
            {MERCHANT_CATEGORIES.map((c) => (
              <option key={c} value={c}>{c.replace(/_/g, " ")}</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Channel</label>
          <select
            value={value.channel}
            onChange={(e) => set("channel", e.target.value as TransactionInput["channel"])}
          >
            {CHANNELS.map((c) => (
              <option key={c} value={c}>{c.replace(/_/g, " ")}</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Distance from home (km)</label>
          <input
            type="number" min="0" step="0.1" required
            value={value.distance_from_home_km}
            onChange={(e) => set("distance_from_home_km", Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Hour of day (0-23)</label>
          <input
            type="number" min="0" max="23" required
            value={value.hour_of_day}
            onChange={(e) => set("hour_of_day", Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Day of week</label>
          <select
            value={value.day_of_week}
            onChange={(e) => set("day_of_week", Number(e.target.value))}
          >
            {DAYS.map((d, i) => (
              <option key={d} value={i}>{d}</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Seconds since last transaction</label>
          <input
            type="number" min="-1" required
            value={value.time_since_last_transaction_sec}
            onChange={(e) => set("time_since_last_transaction_sec", Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Transactions in last hour</label>
          <input
            type="number" min="0" required
            value={value.transaction_velocity_1h}
            onChange={(e) => set("transaction_velocity_1h", Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Transactions in last 24h</label>
          <input
            type="number" min="0" required
            value={value.transaction_velocity_24h}
            onChange={(e) => set("transaction_velocity_24h", Number(e.target.value))}
          />
        </div>
        <div className="field checkbox-field">
          <input
            id="card-present" type="checkbox"
            checked={value.card_present}
            onChange={(e) => set("card_present", e.target.checked)}
          />
          <label htmlFor="card-present">Card physically present</label>
        </div>
        <div className="field checkbox-field">
          <input
            id="new-merchant" type="checkbox"
            checked={value.is_new_merchant}
            onChange={(e) => set("is_new_merchant", e.target.checked)}
          />
          <label htmlFor="new-merchant">First time at this merchant</label>
        </div>
      </div>
      <div className="button-row">
        <button className="primary" type="submit" disabled={loading}>
          {loading ? "Scoring…" : "Check for fraud"}
        </button>
        <button className="secondary" type="button" onClick={onRandomize}>
          🎲 Randomize
        </button>
      </div>
    </form>
  );
}

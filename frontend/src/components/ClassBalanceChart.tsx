import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { MetricsResponse } from "../types";

export default function ClassBalanceChart({ metrics }: { metrics: MetricsResponse }) {
  const cb = metrics.class_balance;
  const data = [
    { name: "Full dataset", legit: cb.raw.legit, fraud: cb.raw.fraud },
    { name: "Train (before SMOTE)", legit: cb.train_before_resampling.legit, fraud: cb.train_before_resampling.fraud },
    { name: "Train (after SMOTE)", legit: cb.train_after_smote.legit, fraud: cb.train_after_smote.fraud },
  ];

  return (
    <div className="card">
      <h2>Class balance: before vs after SMOTE</h2>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="name" tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
          <YAxis tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
          <Tooltip
            contentStyle={{ background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 8 }}
            labelStyle={{ color: "var(--text)" }}
          />
          <Legend />
          <Bar dataKey="legit" name="Legitimate" fill="#4f8ef7" radius={[4, 4, 0, 0]} />
          <Bar dataKey="fraud" name="Fraud" fill="#ef5f6b" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
      <p className="muted">
        SMOTE synthesizes minority-class examples on the training split only — the test
        set keeps the real-world {(metrics.dataset.fraud_rate * 100).toFixed(2)}% fraud rate.
      </p>
    </div>
  );
}
